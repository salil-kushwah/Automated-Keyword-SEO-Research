"""Stage 3: Per-industry Serper.dev SERP fetcher, relatedSearches miner, and Gemini v3 classifier."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

import config
from utils.cache import DiskCache, compute_md5
from utils.filters import has_stale_year, matches_blocklist
from utils.llm import default_genai_client_factory, generate_structured_json
from utils.storage import atomic_write_json, upsert_records

SERP_AUDIT_PROMPT_VERSION = "v4"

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
    """Per-SERP-result classification assigned by Gemini."""

    position: int
    domain: str
    category: ResultCategory


class SerpAuditResult(BaseModel):
    """Structured SERP classification output returned by Gemini v3 audit."""

    keyword: str
    has_clear_tool_intent: bool
    is_navigational: bool
    google_widget_blocks_clicks: bool
    answered_by_one_line_fact: bool
    result_classifications: list[SerpResultClassification]
    weakness_reasons: list[str]
    execution_type: Literal["Client-Side", "Oracle-Backend"]
    verdict: Literal["BUILD", "SKIP"]


def compute_competition_score(
    classifications: list[SerpResultClassification | dict[str, Any]],
) -> float:
    """Compute a deterministic 0-10 competition weakness score using category AND domain strength.

    Higher score = weaker competition (easier to outrank with a dedicated micro-tool).
    Top organic ranks carry higher weight (`max(1, 6 - pos)` for ranks 1-5, `1` for 6-10).
    """
    if not classifications:
        return 0.0

    weighted_sum = 0.0
    total_weight = 0.0
    for item in classifications:
        pos = int(item.position if isinstance(item, SerpResultClassification) else item.get("position", 5))
        cat = str(item.category if isinstance(item, SerpResultClassification) else item.get("category", "other"))
        dom = str(item.domain if isinstance(item, SerpResultClassification) else item.get("domain", ""))
        rank_weight = float(max(1, 6 - pos))
        cat_score = config.get_category_weakness_score(cat, dom)
        weighted_sum += rank_weight * cat_score
        total_weight += rank_weight

    if total_weight <= 0:
        return 0.0
    return round(weighted_sum / total_weight, 2)


def make_serper_cache_key(
    keyword: str,
    gl: str = config.SERPER_GL,
    num_results: int = config.SERPER_NUM_RESULTS,
) -> dict[str, Any]:
    """Create country- and result-count-aware cache key for Serper."""
    return {"q": keyword, "gl": gl.lower(), "num": int(num_results)}


def get_cached_serp(
    keyword: str,
    cache: DiskCache,
    gl: str = config.SERPER_GL,
    num_results: int = config.SERPER_NUM_RESULTS,
) -> dict[str, Any] | None:
    """Lookup Serper cache by `(q, gl, num)` without reusing mismatched `num=5` caches."""
    structured = cache.get(make_serper_cache_key(keyword, gl=gl, num_results=num_results))
    if isinstance(structured, dict):
        return structured
    if gl.lower() == "us":
        legacy_env = cache.get_envelope(keyword)
        if isinstance(legacy_env, dict):
            legacy_resp = legacy_env.get("response")
            legacy_meta = legacy_env.get("metadata") or {}
            legacy_num = legacy_meta.get("num")
            if isinstance(legacy_resp, dict) and legacy_num is not None and int(legacy_num) == int(num_results):
                return legacy_resp
            if isinstance(legacy_resp, dict) and legacy_num is None and int(num_results) == 5:
                return legacy_resp
    return None


def extract_serp_summary(
    serper_payload: dict[str, Any],
    max_results: int = config.SERPER_NUM_RESULTS,
) -> dict[str, Any]:
    """Extract top organic results (up to `max_results`) plus AnswerBox / KnowledgeGraph flags."""
    organic_raw = serper_payload.get("organic", []) or []
    organic_top: list[dict[str, Any]] = []
    for idx, item in enumerate(organic_raw[:max_results], start=1):
        link = str(item.get("link") or "")
        domain = urlparse(link).netloc.lower()
        organic_top.append(
            {
                "position": int(item.get("position") or idx),
                "title": str(item.get("title") or ""),
                "link": link,
                "domain": domain,
                "snippet": str(item.get("snippet") or ""),
            }
        )

    answer_box = serper_payload.get("answerBox")
    knowledge_graph = serper_payload.get("knowledgeGraph")

    summary: dict[str, Any] = {
        "has_answer_box": bool(answer_box),
        "has_knowledge_graph": bool(knowledge_graph),
        "organic_results": organic_top,
    }
    if isinstance(answer_box, dict) and answer_box:
        summary["answer_box"] = {
            k: answer_box.get(k)
            for k in ("title", "answer", "snippet", "link")
            if answer_box.get(k) is not None
        }
    if isinstance(knowledge_graph, dict) and knowledge_graph:
        summary["knowledge_graph"] = {
            k: knowledge_graph.get(k)
            for k in ("title", "type", "description")
            if knowledge_graph.get(k) is not None
        }
    return summary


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
    gl: str = config.SERPER_GL,
    num_results: int = config.SERPER_NUM_RESULTS,
) -> tuple[dict[str, Any], bool]:
    """Fetch SERP from Serper.dev using country- and result-count-aware MD5 cache."""
    cached = get_cached_serp(keyword, cache=cache, gl=gl, num_results=num_results)
    if cached is not None:
        return cached, True

    api_key = (serper_api_key if serper_api_key is not None else config.get_serper_api_key()).strip()
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY is missing. Set it in .env before running uncached Step 3 queries."
        )

    http = session or requests.Session()
    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "q": keyword,
        "gl": gl,
        "num": num_results,
    }
    response = http.post(
        config.SERPER_URL,
        headers=headers,
        json=payload,
        timeout=config.SERPER_TIMEOUT_SEC,
    )
    response.raise_for_status()
    data = response.json()
    cache.set(
        make_serper_cache_key(keyword, gl=gl, num_results=num_results),
        data,
        metadata={"endpoint": config.SERPER_URL, "gl": gl, "num": num_results},
    )
    return data, False


def build_serp_audit_prompt(keyword: str, serp_summary: dict[str, Any]) -> str:
    """Build strict anti-hallucination SERP classification prompt for Gemini v4."""
    serp_json = json.dumps(serp_summary, indent=2, ensure_ascii=False)
    sample_big = ", ".join(sorted(config.BIG_TOOL_DOMAINS)[:15])
    return (
        "You are an SEO micro-tool opportunity auditor.\n"
        "Evaluate ONLY the real Google SERP JSON provided below.\n"
        "STRICT RULES:\n"
        "1. Do NOT invent search volume, keyword difficulty, or numeric competition scores.\n"
        "2. Classify EVERY organic result in `result_classifications` using one exact category:\n"
        f"   - 'big_site_tool': interactive tool on a major authority/incumbent portal (e.g., {sample_big}, etc.)\n"
        "   - 'small_site_tool': interactive tool on a small independent, hobby, or niche single-purpose site\n"
        "   - 'article': blog post, guide, tutorial, documentation, or listicle\n"
        "   - 'forum': Reddit, Quora, StackOverflow, or community thread\n"
        "   - 'official_page': official brand/platform/government homepage, login, pricing, or product landing page\n"
        "   - 'app_store': Google Play, Apple App Store, Microsoft Store, Chrome Web Store\n"
        "   - 'other': directory, video, shopping listing, or unrelated page\n"
        "3. Set has_clear_tool_intent=false and verdict='SKIP' if:\n"
        "   a) The query is troubleshooting, error, review, or info-only ('not uploading', 'review', 'fix', 'examples').\n"
        "   b) The query is an unrelated homonym (e.g., 'ssl tax rate', 'binomial pdf').\n"
        "   c) The SERP is dominated by mobile/desktop app stores for a native app rather than a web tool.\n"
        "4. Set is_navigational=true and verdict='SKIP' ONLY when users want ONE specific website, SaaS product, "
        "or publisher's branded tool (e.g., 'cargo planner', 'wise price calculator', 'rent vs buy calculator nyt').\n"
        "   Generic utility queries (e.g., 'freelance hourly rate') and third-party ecosystem/fee calculators "
        "(e.g., 'stripe fee calculator', 'paypal fee check', 'fiverr fees') are NOT navigational (set "
        "is_navigational=false), even if an official brand page or exact-match generic domain appears.\n"
        "5. Set answered_by_one_line_fact=true and verdict='SKIP' if the query is answered by a simple one-line fact, "
        "definition, or single static number (e.g., 'how much is a board foot' definition).\n"
        "6. Set google_widget_blocks_clicks=true and verdict='SKIP' if has_answer_box or has_knowledge_graph satisfies "
        "the query directly on Google.\n"
        "7. Classify execution_type as 'Client-Side' (pure browser JS/WASM) or 'Oracle-Backend' (DNS/SSL/API server needed).\n"
        "8. Set verdict='BUILD' only if has_clear_tool_intent is true, is_navigational is false, answered_by_one_line_fact "
        "is false, google_widget_blocks_clicks is false, and a micro-tool can realistically compete; else 'SKIP'.\n\n"
        f"Target keyword: {keyword}\n"
        f"SERP JSON:\n{serp_json}\n"
    )


def apply_audit_guardrails(
    audit: SerpAuditResult,
    keyword: str,
) -> SerpAuditResult:
    """Apply big-domain classification upgrades, navigational force-skips, and stale-year invariants."""
    kw_lower = keyword.strip().lower()
    is_nav = audit.is_navigational
    verdict = audit.verdict

    upgraded_classes = [
        item.model_copy(update={"category": "big_site_tool"})
        if item.category == "small_site_tool" and config.is_big_tool_domain(item.domain)
        else item
        for item in audit.result_classifications
    ]

    if kw_lower in config.NAVIGATIONAL_FORCE_SKIP:
        is_nav = True
        verdict = "SKIP"

    if (
        has_stale_year(keyword)
        or not audit.has_clear_tool_intent
        or is_nav
        or audit.google_widget_blocks_clicks
        or audit.answered_by_one_line_fact
        or (upgraded_classes and compute_competition_score(upgraded_classes) < config.MIN_BUILD_COMPETITION_SCORE)
    ):
        verdict = "SKIP"

    return audit.model_copy(
        update={
            "keyword": keyword,
            "is_navigational": is_nav,
            "result_classifications": upgraded_classes,
            "verdict": verdict,
        }
    )


def _audit_serp_with_gemini_raw(
    keyword: str,
    serp_summary: dict[str, Any],
    cache: DiskCache,
    gemini_api_key: str | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    model_name: str = config.GEMINI_MODEL,
    fallback_models: list[str] | None = None,
    exhausted_models: set[str] | None = None,
    model_used_out: list[str] | None = None,
) -> tuple[SerpAuditResult, SerpAuditResult, bool, Any | None]:
    """Audit extracted SERP data via Gemini v4 and return `(raw_audit, guarded_audit, cached, client)`."""
    serp_md5 = compute_md5(serp_summary)
    fallbacks = list(fallback_models if fallback_models is not None else config.GEMINI_FALLBACK_MODELS)
    for m in dict.fromkeys([model_name, *fallbacks]):
        envelope = cache.get_envelope(
            {
                "keyword": keyword,
                "model": m,
                "prompt_version": SERP_AUDIT_PROMPT_VERSION,
                "serp_md5": serp_md5,
            }
        )
        if isinstance(envelope, dict) and isinstance(envelope.get("response"), dict):
            raw_audit = SerpAuditResult.model_validate(envelope["response"])
            if model_used_out is not None:
                model_used_out.append(str((envelope.get("metadata") or {}).get("model") or m))
            return raw_audit, apply_audit_guardrails(raw_audit, keyword), True, client

    prompt = build_serp_audit_prompt(keyword, serp_summary)
    api_key = gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
    used_models: list[str] = []
    raw_audit, active_client = generate_structured_json(
        prompt=prompt,
        schema=SerpAuditResult,
        model_name=model_name,
        temperature=0.1,
        api_key=api_key,
        client=client,
        client_factory=client_factory,
        fallback_models=fallbacks,
        exhausted_models=exhausted_models,
        used_model_out=used_models,
    )
    actual_model = used_models[0] if used_models else model_name
    if model_used_out is not None:
        model_used_out.append(actual_model)
    actual_cache_key = {
        "keyword": keyword,
        "model": actual_model,
        "prompt_version": SERP_AUDIT_PROMPT_VERSION,
        "serp_md5": serp_md5,
    }
    cache.set(
        actual_cache_key,
        raw_audit.model_dump(),
        metadata={"model": actual_model, "prompt_version": SERP_AUDIT_PROMPT_VERSION},
    )
    guarded = apply_audit_guardrails(raw_audit, keyword)
    return raw_audit, guarded, False, active_client


def audit_serp_with_gemini(
    keyword: str,
    serp_summary: dict[str, Any],
    cache: DiskCache,
    gemini_api_key: str | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    model_name: str = config.GEMINI_MODEL,
    fallback_models: list[str] | None = None,
    exhausted_models: set[str] | None = None,
) -> tuple[SerpAuditResult, bool, Any | None]:
    """Audit extracted SERP data via Gemini v4 structured output with MD5 caching."""
    _, guarded, from_cache, active_client = _audit_serp_with_gemini_raw(
        keyword=keyword,
        serp_summary=serp_summary,
        cache=cache,
        gemini_api_key=gemini_api_key,
        client=client,
        client_factory=client_factory,
        model_name=model_name,
        fallback_models=fallback_models,
        exhausted_models=exhausted_models,
    )
    return guarded, from_cache, active_client


def select_candidates_per_industry(
    candidates: list[dict[str, Any]],
    *,
    industry: str = "all",
    max_per_industry: int = config.MAX_SERP_CANDIDATES_PER_INDUSTRY,
    max_candidates: int | None = None,
) -> list[dict[str, Any]]:
    """Select surviving non-stale candidates up to `max_per_industry` per industry."""
    filtered = [
        item
        for item in candidates
        if (industry == "all" or str(item.get("industry") or "general") == industry)
        and not has_stale_year(str(item.get("keyword") or ""))
    ]
    if max_candidates is not None:
        return filtered[:max_candidates] if max_candidates > 0 else filtered

    counts: dict[str, int] = defaultdict(int)
    selected: list[dict[str, Any]] = []
    for item in filtered:
        ind = str(item.get("industry") or "general")
        if max_per_industry <= 0 or counts[ind] < max_per_industry:
            counts[ind] += 1
            selected.append(item)
    return selected


def _load_trend_candidates(
    input_path: Path,
    *,
    industry: str = "all",
    max_per_industry: int = config.MAX_SERP_CANDIDATES_PER_INDUSTRY,
    max_candidates: int | None = None,
) -> list[dict[str, Any]]:
    """Load surviving candidates from Stage 2 and enforce per-industry credit cap."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 2 output not found at {input_path}. Run step 2 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    candidates = data.get("candidates", []) if isinstance(data, dict) else data
    return select_candidates_per_industry(
        list(candidates),
        industry=industry,
        max_per_industry=max_per_industry,
        max_candidates=max_candidates,
    )


def collect_wave2_related_keywords(
    opportunities: list[dict[str, Any]],
    *,
    already_seen_keywords: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract blocklist- and stale-year-filtered `relatedSearches` from `BUILD` verdicts."""
    seen: set[str] = {kw.strip().lower() for kw in (already_seen_keywords or set())}
    for opp in opportunities:
        if opp.get("keyword"):
            seen.add(str(opp["keyword"]).strip().lower())

    wave2: list[dict[str, Any]] = []
    for opp in opportunities:
        if opp.get("audit", {}).get("verdict") not in {"BUILD", "CANDIDATE"}:
            continue
        industry = str(opp.get("industry") or "general")
        parent_kw = str(opp.get("keyword") or "")
        for rel_kw in opp.get("related_searches", []):
            clean = str(rel_kw).strip().lower()
            if not clean or clean in seen or matches_blocklist(clean) or has_stale_year(clean):
                continue
            seen.add(clean)
            wave2.append(
                {
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "keyword": clean,
                    "industry": industry,
                    "parent_keyword": parent_kw,
                    "source": "serper_related",
                }
            )
    return wave2


def _flush_stage3_progress(
    *,
    out_file: Path,
    wave2_file: Path,
    new_opportunities: list[dict[str, Any]],
    industry: str,
    max_per_industry: int,
    serper_cache_hits: int,
    serper_calls: int,
    gemini_cache_hits: int,
    gemini_calls: int,
) -> dict[str, Any]:
    """Upsert completed audits + wave 2 keywords without deleting unreached or wave 2 rows."""
    merged_opportunities = upsert_records(
        out_file,
        list_key="opportunities",
        new_records=new_opportunities,
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    new_wave2 = collect_wave2_related_keywords(new_opportunities)
    merged_wave2 = upsert_records(
        wave2_file,
        list_key="keywords",
        new_records=new_wave2,
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    wave2_payload = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "industry_filter": industry,
        "total_keywords": len(merged_wave2),
        "keywords": merged_wave2,
    }
    atomic_write_json(wave2_file, wave2_payload)

    payload: dict[str, Any] = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "industry_filter": industry,
        "max_per_industry_cap": max_per_industry,
        "audited_count": len(merged_opportunities),
        "build_count": sum(1 for item in merged_opportunities if item.get("audit", {}).get("verdict") == "BUILD"),
        "serper_cache_hits": serper_cache_hits,
        "serper_calls": serper_calls,
        "gemini_cache_hits": gemini_cache_hits,
        "gemini_calls": gemini_calls,
        "wave2_related_count": len(merged_wave2),
        "wave2_related_path": str(wave2_file),
        "opportunities": merged_opportunities,
    }
    atomic_write_json(out_file, payload)
    return payload


def run_serp_audit(
    input_path: Path | None = None,
    output_path: Path | None = None,
    wave2_output_path: Path | None = None,
    cache_dir: Path | None = None,
    industry: str = "all",
    max_per_industry: int = config.MAX_SERP_CANDIDATES_PER_INDUSTRY,
    max_candidates: int | None = None,
    serper_api_key: str | None = None,
    gemini_api_key: str | None = None,
    session: requests.Session | None = None,
    genai_client_factory: Callable[[str], Any] = default_genai_client_factory,
    gemini_delay_sec: float = config.GEMINI_DELAY_SEC,
) -> dict[str, Any]:
    """Run Stage 3 Serper fetch, relatedSearches extraction, and Gemini v4 audit.

    Upserts into `3_audited_opportunities.json` so full runs, `--industry` runs,
    wave 2 rows, and interrupted partial runs never lose existing rows.
    """
    in_file = Path(input_path or config.TREND_FILTERED_PATH)
    out_file = Path(output_path or config.AUDITED_OPPORTUNITIES_PATH)
    wave2_file = Path(wave2_output_path or config.WAVE2_RELATED_KEYWORDS_PATH)
    base_cache_dir = Path(cache_dir or config.CACHE_DIR)
    serper_cache = DiskCache(base_cache_dir, namespace="serper")
    gemini_cache = DiskCache(base_cache_dir, namespace="gemini")

    candidates = _load_trend_candidates(
        in_file,
        industry=industry,
        max_per_industry=max_per_industry,
        max_candidates=max_candidates,
    )
    http = session or requests.Session()
    gemini_client: Any | None = None

    serper_cache_hits = 0
    serper_calls = 0
    gemini_cache_hits = 0
    gemini_calls = 0
    exhausted_models: set[str] = set()
    new_opportunities: list[dict[str, Any]] = []

    try:
        for idx, candidate in enumerate(candidates, start=1):
            keyword = candidate["keyword"]
            raw_serp, serper_cached = fetch_serper_serp(
                keyword=keyword,
                cache=serper_cache,
                serper_api_key=serper_api_key,
                session=http,
            )
            if serper_cached:
                serper_cache_hits += 1
            else:
                serper_calls += 1

            serp_summary = extract_serp_summary(raw_serp)
            serp_extras = extract_serp_extras(raw_serp)
            audit_models_used: list[str] = []
            raw_audit, audit, gemini_cached, gemini_client = _audit_serp_with_gemini_raw(
                keyword=keyword,
                serp_summary=serp_summary,
                cache=gemini_cache,
                gemini_api_key=gemini_api_key,
                client=gemini_client,
                client_factory=genai_client_factory,
                exhausted_models=exhausted_models,
                model_used_out=audit_models_used,
            )
            if gemini_cached:
                gemini_cache_hits += 1
            else:
                gemini_calls += 1
                if gemini_delay_sec > 0:
                    time.sleep(gemini_delay_sec)

            comp_score = compute_competition_score(audit.result_classifications)
            audit_dict = audit.model_dump()
            audit_dict["competition_score"] = comp_score
            audit_dict["weak_serp_score"] = comp_score
            audit_dict["raw_is_navigational"] = raw_audit.is_navigational
            audit_dict["raw_verdict"] = raw_audit.verdict
            audit_dict["model_used"] = audit_models_used[0] if audit_models_used else config.GEMINI_MODEL

            new_opportunities.append(
                {
                    **candidate,
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "industry": str(candidate.get("industry") or "general"),
                    "has_answer_box": serp_summary["has_answer_box"],
                    "has_knowledge_graph": serp_summary["has_knowledge_graph"],
                    "top_domains": [r["domain"] for r in serp_summary["organic_results"] if r.get("domain")],
                    "organic_results": serp_summary["organic_results"],
                    "related_searches": serp_extras["related_searches"],
                    "people_also_ask": serp_extras["people_also_ask"],
                    "audit": audit_dict,
                }
            )

            if idx % 10 == 0 or idx == len(candidates):
                print(
                    f"  [Step 3 progress] {idx}/{len(candidates)} audited "
                    f"(serper_calls={serper_calls}, gemini_calls={gemini_calls})",
                    flush=True,
                )
                _flush_stage3_progress(
                    out_file=out_file,
                    wave2_file=wave2_file,
                    new_opportunities=new_opportunities,
                    industry=industry,
                    max_per_industry=max_per_industry,
                    serper_cache_hits=serper_cache_hits,
                    serper_calls=serper_calls,
                    gemini_cache_hits=gemini_cache_hits,
                    gemini_calls=gemini_calls,
                )
    except BaseException:
        if new_opportunities:
            _flush_stage3_progress(
                out_file=out_file,
                wave2_file=wave2_file,
                new_opportunities=new_opportunities,
                industry=industry,
                max_per_industry=max_per_industry,
                serper_cache_hits=serper_cache_hits,
                serper_calls=serper_calls,
                gemini_cache_hits=gemini_cache_hits,
                gemini_calls=gemini_calls,
            )
        raise

    return _flush_stage3_progress(
        out_file=out_file,
        wave2_file=wave2_file,
        new_opportunities=new_opportunities,
        industry=industry,
        max_per_industry=max_per_industry,
        serper_cache_hits=serper_cache_hits,
        serper_calls=serper_calls,
        gemini_cache_hits=gemini_cache_hits,
        gemini_calls=gemini_calls,
    )
