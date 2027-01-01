"""SERP audit: pick keywords with proven volume, fetch page one, and label each result."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import urlparse

import requests
from pydantic import BaseModel

import config
from pipeline.triage import triage_keywords
from pipeline.volume import group_by_canonical, load_audited, load_keyword_pool, volume_range
from utils.cache import DiskCache, compute_md5
from utils.filters import audit_key, canonicalize_for_dedup, extract_root_domain, has_tool_word, is_google_native_tool, title_names_same_tool
from utils.gkp import load_gkp_lookup, normalize_gkp_keyword, same_searches_key
from utils.llm import GeminiDailyQuotaError, default_genai_client_factory, generate_structured_json
from utils.scoring import build_pass_odds
from utils.storage import atomic_write_json, upsert_records

SERP_AUDIT_PROMPT_VERSION = "v7"
_FLUSH_EVERY = 10

ResultCategory = Literal[
    "big_site_tool",
    "small_site_tool",
    "article",
    "forum",
    "official_page",
    "app_store",
    "other",
]


class SerpResultClassification(BaseModel):
    """Page type of one search result."""

    position: int
    domain: str
    category: ResultCategory


class SerpAIClassification(BaseModel):
    """What Gemini reads off one results page. Python makes every decision."""

    keyword: str
    has_clear_tool_intent: bool
    is_navigational: bool
    google_widget_blocks_clicks: bool
    answered_by_one_line_fact: bool
    result_classifications: list[SerpResultClassification]
    weakness_reasons: list[str]
    execution_type: Literal["Client-Side", "Oracle-Backend"]


class SerperStopError(RuntimeError):
    """Serper refused the request in a way that will affect every keyword (key, credits)."""


def make_serper_cache_key(
    keyword: str,
    gl: str = config.DEFAULT_COUNTRY,
    num_results: int = config.SERPER_NUM_RESULTS,
    hl: str = config.DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Create country-, language-, and result-count-aware cache key for Serper."""
    return {"q": keyword, "gl": gl.lower(), "hl": hl.lower(), "num": int(num_results)}


def get_cached_serp(
    keyword: str,
    cache: DiskCache,
    gl: str = config.DEFAULT_COUNTRY,
    num_results: int = config.SERPER_NUM_RESULTS,
    hl: str = config.DEFAULT_LANGUAGE,
) -> dict[str, Any] | None:
    """Lookup Serper cache, reusing existing 5-result SERPs when `num_results=10` misses."""
    gl_clean = gl.lower()
    hl_clean = hl.lower()
    structured = cache.get(
        make_serper_cache_key(keyword, gl=gl_clean, num_results=num_results, hl=hl_clean)
    )
    if isinstance(structured, dict):
        return structured

    if int(num_results) > 5:
        fallback_5_keys: list[dict[str, Any]] = [
            make_serper_cache_key(keyword, gl=gl_clean, num_results=5, hl=hl_clean),
        ]
        if hl_clean == "en":
            fallback_5_keys.append({"q": keyword, "gl": gl_clean, "num": 5})
            fallback_5_keys.append({"q": keyword, "gl": gl_clean})
        for fk in fallback_5_keys:
            hit = cache.get(fk)
            if isinstance(hit, dict):
                return hit

    if gl_clean == "us" and hl_clean == "en":
        legacy_env = cache.get_envelope(keyword)
        if isinstance(legacy_env, dict):
            legacy_resp = legacy_env.get("response")
            legacy_meta = legacy_env.get("metadata") or {}
            legacy_gl = str(legacy_meta.get("gl") or "us").lower()
            legacy_num = legacy_meta.get("num")
            if (
                isinstance(legacy_resp, dict)
                and legacy_gl == "us"
                and (
                    legacy_num is None
                    or int(legacy_num) == int(num_results)
                    or (int(num_results) > 5 and int(legacy_num) == 5)
                )
            ):
                return legacy_resp
    return None


def extract_serp_summary(
    serper_payload: dict[str, Any],
    max_results: int = config.SERPER_NUM_RESULTS,
) -> dict[str, Any]:
    """Extract the organic results.

    Serper's responses for this project contain no answer boxes or AI Overviews, so their
    absence says nothing and is deliberately not recorded.
    """
    organic: list[dict[str, Any]] = []
    for idx, item in enumerate((serper_payload.get("organic") or [])[:max_results], start=1):
        link = str(item.get("link") or "")
        organic.append(
            {
                "position": int(item.get("position") or idx),
                "title": str(item.get("title") or ""),
                "link": link,
                "domain": urlparse(link).netloc.lower(),
                "snippet": str(item.get("snippet") or ""),
            }
        )
    return {
        "has_knowledge_graph": bool(serper_payload.get("knowledgeGraph")),
        "organic_results": organic,
    }


def extract_serp_extras(serper_payload: dict[str, Any]) -> dict[str, list[str]]:
    """Extract zero-cost `relatedSearches` queries and `peopleAlsoAsk` questions."""
    related_raw = serper_payload.get("relatedSearches", []) or []
    paa_raw = serper_payload.get("peopleAlsoAsk", []) or []

    related_searches: list[str] = []
    seen_rel: set[str] = set()
    for entry in related_raw:
        if isinstance(entry, dict):
            query = str(entry.get("query") or "").strip().lower()
            if query and query not in seen_rel:
                seen_rel.add(query)
                related_searches.append(query)

    people_also_ask: list[str] = []
    seen_paa: set[str] = set()
    for entry in paa_raw:
        if isinstance(entry, dict):
            question = str(entry.get("question") or "").strip()
            if question and question not in seen_paa:
                seen_paa.add(question)
                people_also_ask.append(question)

    return {
        "related_searches": related_searches,
        "people_also_ask": people_also_ask,
    }


def fetch_serper_serp(
    keyword: str,
    cache: DiskCache,
    serper_api_key: str | None = None,
    session: requests.Session | None = None,
    gl: str = config.DEFAULT_COUNTRY,
    num_results: int = config.SERPER_NUM_RESULTS,
    hl: str = config.DEFAULT_LANGUAGE,
) -> tuple[dict[str, Any], bool]:
    """Fetch a SERP, retrying temporary failures. Returns `(payload, from_cache)`."""
    cached = get_cached_serp(keyword, cache=cache, gl=gl, num_results=num_results, hl=hl)
    if cached is not None:
        return cached, True

    api_key = (serper_api_key if serper_api_key is not None else config.get_serper_api_key()).strip()
    if not api_key:
        raise SerperStopError("SERPER_API_KEY is missing. Add it to .env.")

    http = session or requests.Session()
    for attempt in range(config.SERPER_MAX_RETRIES + 1):
        last_attempt = attempt == config.SERPER_MAX_RETRIES
        try:
            response = http.post(
                config.SERPER_URL,
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": keyword, "gl": gl, "hl": hl, "num": num_results},
                timeout=config.SERPER_TIMEOUT_SEC,
            )
        except (requests.Timeout, requests.ConnectionError):
            if last_attempt:
                raise
        else:
            if response.status_code in (400, 401, 402, 403):
                raise SerperStopError(
                    f"Serper returned HTTP {response.status_code}: {response.text[:200]} "
                    "(check the API key and remaining credits)"
                )
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                data = response.json()
                cache.set(
                    make_serper_cache_key(keyword, gl=gl, num_results=num_results, hl=hl),
                    data,
                    metadata={"gl": gl, "hl": hl, "num": num_results},
                )
                return data, False
            if last_attempt:
                response.raise_for_status()
        time.sleep(2.0 * 2**attempt)
    raise RuntimeError("unreachable")


def build_serp_audit_prompt(keyword: str, serp_summary: dict[str, Any]) -> str:
    """Build the classification prompt."""
    serp_json = json.dumps(serp_summary, indent=2, ensure_ascii=False)
    return (
        "You label Google results pages. Use ONLY the JSON below and never invent metrics.\n"
        "1. Give EVERY organic result one category in `result_classifications`:\n"
        "   - 'big_site_tool': interactive tool on a large, well-known site\n"
        "   - 'small_site_tool': interactive tool on a small or single-purpose site\n"
        "   - 'article': blog post, guide, tutorial, documentation, or listicle\n"
        "   - 'forum': Reddit, Quora, StackOverflow, or community thread\n"
        "   - 'official_page': brand, platform, or government homepage, login, pricing, or product page\n"
        "   - 'app_store': Google Play, App Store, Microsoft Store, Chrome Web Store\n"
        "   - 'other': directory, video, shopping listing, or unrelated page\n"
        "2. has_clear_tool_intent=false if the searcher wants troubleshooting, reviews, definitions, a native "
        "app, or if the query mixes unrelated meanings.\n"
        "3. is_navigational=true ONLY when searchers want one specific website or branded product. Generic tools, "
        "and third-party fee or rate tools about a platform, are NOT navigational.\n"
        "4. answered_by_one_line_fact=true if a single static number or definition fully answers the query.\n"
        "5. google_widget_blocks_clicks=true if Google itself is well known to answer this query with its own "
        "built-in tool.\n"
        "6. execution_type: 'Client-Side' if browser JavaScript alone can do the job, else 'Oracle-Backend'.\n"
        "7. weakness_reasons: short facts visible in the JSON about what the ranking pages lack.\n\n"
        f"Keyword: {keyword}\nSERP JSON:\n{serp_json}\n"
    )


def align_classifications(
    organic_results: list[dict[str, Any]],
    classifications: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach labels to the real results by position; missing labels become 'other'."""
    by_position = {int(c.get("position") or 0): str(c.get("category") or "other") for c in classifications}
    return [
        {
            "position": int(r["position"]),
            "domain": str(r.get("domain") or ""),
            "category": by_position.get(int(r["position"]), "other"),
        }
        for r in organic_results
    ]


def correct_page_types(
    keyword: str, organic_results: list[dict[str, Any]], classifications: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Count calculators with explanatory text as tools; Gemini often labels them articles."""
    corrected = []
    for result, row in zip(organic_results, classifications):
        hosts_no_tools = extract_root_domain(row["domain"]) in config.NEVER_TOOL_DOMAINS
        if row["category"] == "article" and not hosts_no_tools and title_names_same_tool(
            keyword, str(result.get("title") or "")
        ):
            row = {**row, "category": "small_site_tool"}
        corrected.append(row)
    return corrected


def classify_serp(
    keyword: str,
    serp_summary: dict[str, Any],
    cache: DiskCache,
    *,
    gemini_api_key: str | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    exhausted_models: set[str] | None = None,
) -> tuple[dict[str, Any], bool, Any | None]:
    """Classify one SERP. Returns `(audit, from_cache, client)`."""
    key = {"keyword": keyword, "v": SERP_AUDIT_PROMPT_VERSION, "serp_md5": compute_md5(serp_summary)}
    envelope = cache.get_envelope(key)
    if envelope is not None:
        return {**envelope["response"], "model_used": envelope["metadata"].get("model")}, True, client

    used: list[str] = []
    parsed, client = generate_structured_json(
        prompt=build_serp_audit_prompt(keyword, serp_summary),
        schema=SerpAIClassification,
        model_name=config.GEMINI_MODEL,
        temperature=0.0,
        api_key=gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key(),
        client=client,
        client_factory=client_factory,
        fallback_models=config.GEMINI_FALLBACK_MODELS,
        exhausted_models=exhausted_models,
        used_model_out=used,
    )
    audit = parsed.model_dump()
    audit["keyword"] = keyword
    audit["result_classifications"] = align_classifications(
        serp_summary["organic_results"], audit["result_classifications"]
    )
    model = used[0] if used else config.GEMINI_MODEL
    cache.set(key, audit, metadata={"model": model})
    return {**audit, "model_used": model}, False, client


def find_dominant_domain(organic_results: list[dict[str, Any]]) -> str | None:
    """Return the site holding 3+ of the top 5 results, which signals a brand search."""
    roots = [extract_root_domain(str(r.get("domain") or "")) for r in organic_results[:5]]
    top = Counter(r for r in roots if r).most_common(1)
    return top[0][0] if top and top[0][1] >= config.SERP_DOMINANT_ROOT_THRESHOLD else None


def _priority(candidate: dict[str, Any], topic: str, odds: Callable[[str, int], float]) -> float:
    """Expected value of auditing: searches x ad value x how often similar keywords were winnable."""
    return candidate["_demand"] * config.get_topic_rpm(topic)[1] * odds(topic, candidate["_volume_low"])


def _share_between_topics(
    ordered: list[dict[str, Any]], labels: dict[str, dict[str, Any]], budget: int, audited: list[str]
) -> list[dict[str, Any]]:
    """Take the best `budget` keywords, capping each topic while other topics still have some.

    "fence calculator wood" mostly repeats the result of "fence calculator", so longer versions of an
    audited or chosen keyword wait until nothing else is left.
    """
    parents = {words for k in audited if len(words := frozenset(k.split())) > 1}
    cap = max(1, int(budget * config.AUDIT_MAX_TOPIC_SHARE))
    taken: Counter[str] = Counter()
    first: list[dict[str, Any]] = []
    spare: list[dict[str, Any]] = []
    repeats: list[dict[str, Any]] = []
    for candidate in ordered:
        topic = labels[candidate["keyword"]]["topic"]
        words = frozenset(candidate["keyword"].split())
        if any(parent < words for parent in parents):
            repeats.append(candidate)
            continue
        if taken[topic] >= cap:
            spare.append(candidate)
            continue
        first.append(candidate)
        taken[topic] += 1
        if len(words) > 1:
            parents.add(words)
    return (first + spare + repeats)[:budget]


def select_audit_candidates(
    workspace: config.Workspace, industry: str = "all", past: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Return unaudited keywords with enough volume, most promising first.

    `past` is the ranked rows of earlier audits; kinds of keyword that kept failing move down.
    """
    odds = build_pass_odds(past or [])
    gkp = load_gkp_lookup(workspace.gkp)
    audited_keywords = [row["keyword"] for row in load_audited(workspace)]
    audited = {canonicalize_for_dedup(k) for k in audited_keywords}
    covered = {same_searches_key(gkp.get(normalize_gkp_keyword(k))) for k in audited_keywords} - {None}
    covered |= {("page", audit_key(k)) for k in audited_keywords}
    candidates: list[dict[str, Any]] = []
    for canonical, members in group_by_canonical(load_keyword_pool(workspace, industry)).items():
        if canonical in audited:
            continue
        known = [(volume_range(gkp.get(m["keyword"])), m) for m in members]
        known = [(volume, m) for volume, m in known if volume is not None]
        if not known:
            continue
        volume, best = max(known, key=lambda pair: pair[0][1])
        if volume[0] < config.MIN_MONTHLY_SEARCHES:
            continue
        keyword = best["keyword"]
        demand = volume[1] * (1.0 if has_tool_word(keyword) else 0.3)
        demand *= config.AUDIT_NATIVE_FACTOR if is_google_native_tool(keyword) else 1.0
        # A new site cannot win "mortgage calculator"; spend credits there last.
        demand *= config.HEAD_TERM_FACTOR if volume[0] >= config.HEAD_TERM_MIN_SEARCHES else 1.0
        candidate = {**best, "_demand": demand, "_volume_low": volume[0]}
        candidates.append({**candidate, "_priority": _priority(candidate, best["industry"], odds)})
    # On a tie, prefer a phrase people typed (autocomplete) over Planner's, and the plainer wording.
    candidates.sort(
        key=lambda c: (-c["_priority"], c["source"] == "planner", len(c["keyword"].split()), c["keyword"])
    )

    # One credit per set of searches: synonyms and folded variants share one results page.
    unique: list[dict[str, Any]] = []
    for candidate in candidates:
        entry = gkp.get(candidate["keyword"]) or {}
        keys = {same_searches_key(entry), entry.get("keyword"), ("page", audit_key(candidate["keyword"]))} - {None}
        if keys & covered:
            continue
        covered |= keys
        unique.append(candidate)
    return unique


def run_serp_audit(
    workspace: config.Workspace,
    *,
    industry: str = "all",
    budget: int = config.DEFAULT_SERP_BUDGET,
    past: list[dict[str, Any]] | None = None,
    serper_api_key: str | None = None,
    gemini_api_key: str | None = None,
    session: requests.Session | None = None,
    genai_client_factory: Callable[[str], Any] = default_genai_client_factory,
    gemini_delay_sec: float = config.GEMINI_DELAY_SEC,
) -> dict[str, Any]:
    """Audit up to `budget` new keywords, saving progress as it goes."""
    candidates = select_audit_candidates(workspace, industry, past)
    # Triage is free, so look past the budget and spend credits only on real tool searches.
    shortlist = candidates[: max(0, budget) * 3]
    labels = triage_keywords(
        {c["keyword"]: c["industry"] for c in shortlist},
        gemini_api_key=gemini_api_key,
        client_factory=genai_client_factory,
        batch_delay_sec=gemini_delay_sec,
    )
    rejected = [
        c["keyword"]
        for c in shortlist
        if not labels[c["keyword"]]["is_tool_query"] or labels[c["keyword"]]["is_medical"]
    ]
    chosen = [c for c in shortlist if c["keyword"] not in set(rejected)]
    # A keyword is found under one seed's industry but may be about another; now its real topic is known.
    odds = build_pass_odds(past or [])
    chosen.sort(key=lambda c: -_priority(c, labels[c["keyword"]]["topic"], odds))  # stable: keeps tie order
    chosen = _share_between_topics(
        chosen, labels, max(0, budget), [row["keyword"] for row in load_audited(workspace)]
    )

    serper_cache = DiskCache(config.CACHE_DIR, namespace="serper")
    gemini_cache = DiskCache(config.CACHE_DIR, namespace="gemini")
    http = session or requests.Session()
    client: Any | None = None
    exhausted: set[str] = set()
    done: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    stats = {"serper_calls": 0, "serper_cache_hits": 0, "gemini_calls": 0, "gemini_cache_hits": 0}
    stopped_reason: str | None = None
    consecutive_failures = 0

    def _save() -> dict[str, Any]:
        merged = upsert_records(
            workspace.audited,
            list_key="opportunities",
            new_records=done,
            expected_schema_version=config.DATA_SCHEMA_VERSION,
        )
        payload = {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "gl": workspace.gl,
            "hl": workspace.hl,
            "audited_count": len(merged),
            "opportunities": merged,
        }
        atomic_write_json(workspace.audited, payload)
        return payload

    try:
        for index, candidate in enumerate(chosen, start=1):
            keyword = candidate["keyword"]
            try:
                raw, from_cache = fetch_serper_serp(
                    keyword,
                    serper_cache,
                    serper_api_key=serper_api_key,
                    session=http,
                    gl=workspace.gl,
                    hl=workspace.hl,
                )
                stats["serper_cache_hits" if from_cache else "serper_calls"] += 1
                summary = extract_serp_summary(raw)
                if not summary["organic_results"]:
                    raise ValueError("Serper returned no organic results")
                audit, from_cache, client = classify_serp(
                    keyword,
                    summary,
                    gemini_cache,
                    gemini_api_key=gemini_api_key,
                    client=client,
                    client_factory=genai_client_factory,
                    exhausted_models=exhausted,
                )
            except SerperStopError as exc:
                stopped_reason = str(exc)
                break
            except GeminiDailyQuotaError:
                stopped_reason = "Gemini daily quota reached; run the audit again tomorrow to continue."
                break
            except Exception as exc:  # noqa: BLE001 - one bad keyword must not cost the rest of the run
                failed.append({"keyword": keyword, "error": str(exc)[:200]})
                print(f"  [Audit] '{keyword}' failed: {str(exc)[:200]}", flush=True)
                consecutive_failures += 1
                if consecutive_failures >= config.AUDIT_MAX_CONSECUTIVE_FAILURES:
                    stopped_reason = f"{consecutive_failures} failures in a row, last: {str(exc)[:200]}"
                    break
                continue
            consecutive_failures = 0
            stats["gemini_cache_hits" if from_cache else "gemini_calls"] += 1
            done.append(
                {
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "keyword": keyword,
                    "industry": candidate["industry"],
                    "source": candidate["source"],
                    "audited_at": datetime.now(timezone.utc).isoformat(),
                    **summary,
                    **extract_serp_extras(raw),
                    "audit": audit,
                }
            )
            if not from_cache and gemini_delay_sec > 0:
                time.sleep(gemini_delay_sec)
            if index % _FLUSH_EVERY == 0:
                _save()
                print(f"  [Audit] {index}/{len(chosen)} done", flush=True)
    finally:
        if done:
            _save()

    return {
        "candidates_available": len(candidates),
        "rejected_by_triage": rejected,
        "selected": len(chosen),
        "audited_this_run": len(done),
        "failed": failed,
        "stopped_reason": stopped_reason,
        **stats,
    }
