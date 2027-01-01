"""Stage 3: Per-industry Serper.dev SERP fetcher, relatedSearches miner, and Gemini v3 classifier."""

from __future__ import annotations

import json
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

import config
from utils.cache import DiskCache, compute_md5
from utils.filters import (
    extract_root_domain,
    find_exact_match_domains,
    has_stale_year,
    matches_blocklist,
)
from utils.keyword_planner import load_gkp_metrics
from utils.llm import (
    GeminiDailyQuotaError,
    default_genai_client_factory,
    generate_structured_json,
)
from utils.storage import atomic_write_json, upsert_records

SERP_AUDIT_PROMPT_VERSION = "v6"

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


class SerpAIClassification(BaseModel):
    """Structured SERP classification output returned by Gemini (verdict computed in Python)."""

    keyword: str
    has_clear_tool_intent: bool
    is_navigational: bool
    google_widget_blocks_clicks: bool
    answered_by_one_line_fact: bool
    result_classifications: list[SerpResultClassification]
    weakness_reasons: list[str]
    execution_type: Literal["Client-Side", "Oracle-Backend"]


class SerpAuditResult(SerpAIClassification):
    """Full SERP audit result including the Python-computed verdict."""

    verdict: Literal["BUILD", "CANDIDATE", "LOW_DEMAND", "SKIP"] = "SKIP"


def compute_verdict_from_signals(
    *,
    keyword: str,
    has_clear_tool_intent: bool,
    is_navigational: bool,
    google_widget_blocks_clicks: bool,
    answered_by_one_line_fact: bool,
    competition_score: float | None,
    has_classifications: bool = True,
    monthly_searches: int | None = None,
    normalized_interest: float | None = None,
    cross_industry_interest: float | None = None,
    demand_status: str | None = None,
    evaluate_trends_demand: bool = False,
    reasons_out: list[str] | None = None,
) -> str:
    """Deterministically calculate keyword verdict in Python from classified signals and demand."""
    reasons: list[str] = []
    stale = has_stale_year(keyword)
    too_strong = (
        has_classifications
        and competition_score is not None
        and competition_score < config.MIN_BUILD_COMPETITION_SCORE
    )
    if stale:
        reasons.append("Stale year in keyword")
    if not has_clear_tool_intent:
        reasons.append("No clear web-tool intent")
    if is_navigational:
        reasons.append("Navigational / brand-dominated query")
    if google_widget_blocks_clicks:
        reasons.append("Google widget satisfies query")
    if answered_by_one_line_fact:
        reasons.append("Answered by one-line fact")
    if too_strong:
        reasons.append("Competition too strong (< MIN_BUILD_COMPETITION_SCORE)")

    if reasons_out is not None:
        for r in reasons:
            if r not in reasons_out:
                reasons_out.append(r)

    if (
        stale
        or not has_clear_tool_intent
        or is_navigational
        or google_widget_blocks_clicks
        or answered_by_one_line_fact
        or too_strong
    ):
        return "SKIP"

    if monthly_searches is not None:
        if monthly_searches < config.MIN_BUILD_MONTHLY_SEARCHES:
            return "LOW_DEMAND"
        return "BUILD"

    if evaluate_trends_demand:
        if (
            demand_status == "unknown"
            or normalized_interest is None
            or cross_industry_interest is None
        ):
            return "UNKNOWN_DEMAND"
        if cross_industry_interest < config.MIN_BUILD_INTEREST:
            return "LOW_DEMAND"

    return "CANDIDATE"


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
    hl: str = config.SERPER_HL,
) -> dict[str, Any]:
    """Create country-, language-, and result-count-aware cache key for Serper."""
    return {"q": keyword, "gl": gl.lower(), "hl": hl.lower(), "num": int(num_results)}


def get_cached_serp(
    keyword: str,
    cache: DiskCache,
    gl: str = config.SERPER_GL,
    num_results: int = config.SERPER_NUM_RESULTS,
    hl: str = config.SERPER_HL,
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
    ai_overview_key = next(
        (k for k in ("aiOverview", "ai_overview", "aiOverviewData") if k in serper_payload),
        None,
    )
    if ai_overview_key is None:
        has_ai_overview = "unknown"
        ai_overview_val = None
    else:
        ai_overview_val = serper_payload.get(ai_overview_key)
        has_ai_overview = "yes" if ai_overview_val else "no"

    summary: dict[str, Any] = {
        "has_answer_box": bool(answer_box),
        "has_knowledge_graph": bool(knowledge_graph),
        "has_ai_overview": has_ai_overview,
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
    if isinstance(ai_overview_val, dict) and ai_overview_val:
        summary["ai_overview"] = {
            k: ai_overview_val.get(k)
            for k in ("title", "text", "snippet", "markdown", "textBlocks")
            if ai_overview_val.get(k) is not None
        }
    elif isinstance(ai_overview_val, str) and ai_overview_val.strip():
        summary["ai_overview"] = {"text": ai_overview_val.strip()}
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
    hl: str = config.SERPER_HL,
) -> tuple[dict[str, Any], bool]:
    """Fetch SERP from Serper.dev using country-, language-, and result-count-aware cache."""
    cached = get_cached_serp(keyword, cache=cache, gl=gl, num_results=num_results, hl=hl)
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
        "hl": hl,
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
        make_serper_cache_key(keyword, gl=gl, num_results=num_results, hl=hl),
        data,
        metadata={"endpoint": config.SERPER_URL, "gl": gl, "hl": hl, "num": num_results},
    )
    return data, False


def detect_brand_serp_signals(
    keyword: str,
    domains: list[str],
    *,
    top_n: int = 5,
    dominant_threshold: int = config.SERP_DOMINANT_ROOT_THRESHOLD,
) -> tuple[str | None, int, list[str]]:
    """Detect general brand/domain dominance and exact-match domain review flags.

    Returns `(dominant_root, dominant_count, exact_match_roots)`:
    - `dominant_root` is set when a single root domain holds `>= dominant_threshold` of top N.
    - `exact_match_roots` lists top-N root domains matching the query (flag for review, never auto-skip).
    """
    top_roots = [extract_root_domain(d) for d in domains[:top_n] if extract_root_domain(d)]
    dominant_root: str | None = None
    dominant_count = 0
    if top_roots:
        root, count = Counter(top_roots).most_common(1)[0]
        if count >= dominant_threshold:
            dominant_root = root
            dominant_count = count
    emd_roots = find_exact_match_domains(keyword, domains, top_n=top_n)
    return dominant_root, dominant_count, emd_roots


def build_serp_audit_prompt(keyword: str, serp_summary: dict[str, Any]) -> str:
    """Build strict anti-hallucination SERP classification prompt for Gemini v6."""
    serp_json = json.dumps(serp_summary, indent=2, ensure_ascii=False)
    sample_big = ", ".join(sorted(config.BIG_TOOL_DOMAINS)[:15])
    return (
        "You are an SEO micro-tool SERP classifier.\n"
        "Classify ONLY the real Google SERP JSON provided below. Do NOT decide BUILD/SKIP; Python computes the verdict.\n"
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
        "3. Set has_clear_tool_intent=false if:\n"
        "   a) The query seeks troubleshooting, error help, reviews, or definitions rather than an interactive utility.\n"
        "   b) The query mixes unrelated concepts or homonyms.\n"
        "   c) The SERP is dominated by mobile/desktop app stores for a native app rather than a web tool.\n"
        "4. Set is_navigational=true ONLY when users want ONE specific website, SaaS product, "
        "or named publisher's own branded tool.\n"
        "   Generic utility queries and third-party ecosystem fee/rate tools (for a platform or payment network) "
        "are NOT navigational (set is_navigational=false), even if an official brand page or exact-match generic domain appears.\n"
        "5. Set answered_by_one_line_fact=true if the query is answered by a simple one-line fact, "
        "definition, or single static number.\n"
        "6. Set google_widget_blocks_clicks=true if has_answer_box, has_knowledge_graph, or has_ai_overview=='yes' "
        "satisfies the query directly on Google.\n"
        "7. Classify execution_type as 'Client-Side' (pure browser JS/WASM) or 'Oracle-Backend' (DNS/SSL/API server needed).\n"
        "8. In weakness_reasons, list concise observations grounded strictly in the SERP JSON.\n\n"
        f"Target keyword: {keyword}\n"
        f"SERP JSON:\n{serp_json}\n"
    )


def apply_audit_guardrails(
    audit: SerpAIClassification,
    keyword: str,
    *,
    monthly_searches: int | None = None,
    top_domains: list[str] | None = None,
    review_reasons_out: list[str] | None = None,
) -> SerpAuditResult:
    """Apply domain upgrades, general brand concentration / EMD rules, and compute verdict in Python."""
    is_nav = audit.is_navigational

    upgraded_classes = [
        item.model_copy(update={"category": "big_site_tool"})
        if item.category == "small_site_tool" and config.is_big_tool_domain(item.domain)
        else item
        for item in audit.result_classifications
    ]

    serp_domains = (
        list(top_domains)
        if top_domains is not None
        else [item.domain for item in upgraded_classes if item.domain]
    )
    dominant_root, dominant_count, emd_roots = detect_brand_serp_signals(keyword, serp_domains)
    reasons = list(audit.weakness_reasons)
    if dominant_root is not None:
        is_nav = True
        msg = f"Brand concentration: '{dominant_root}' holds {dominant_count}/5 top results"
        if msg not in reasons:
            reasons.append(msg)

    if emd_roots and review_reasons_out is not None:
        emd_msg = f"Exact-match domain in top 5 ({', '.join(emd_roots)}) - verify not a brand"
        if emd_msg not in review_reasons_out:
            review_reasons_out.append(emd_msg)

    comp_score = compute_competition_score(upgraded_classes) if upgraded_classes else None
    verdict = compute_verdict_from_signals(
        keyword=keyword,
        has_clear_tool_intent=audit.has_clear_tool_intent,
        is_navigational=is_nav,
        google_widget_blocks_clicks=audit.google_widget_blocks_clicks,
        answered_by_one_line_fact=audit.answered_by_one_line_fact,
        competition_score=comp_score,
        has_classifications=bool(upgraded_classes),
        monthly_searches=monthly_searches,
        evaluate_trends_demand=False,
        reasons_out=reasons,
    )

    return SerpAuditResult(
        keyword=keyword,
        has_clear_tool_intent=audit.has_clear_tool_intent,
        is_navigational=is_nav,
        google_widget_blocks_clicks=audit.google_widget_blocks_clicks,
        answered_by_one_line_fact=audit.answered_by_one_line_fact,
        result_classifications=upgraded_classes,
        weakness_reasons=reasons,
        execution_type=audit.execution_type,
        verdict=verdict,  # type: ignore[arg-type]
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
    monthly_searches: int | None = None,
    review_reasons_out: list[str] | None = None,
) -> tuple[SerpAIClassification, SerpAuditResult, bool, Any | None]:
    """Classify SERP via Gemini v6 (AI only classifies) and compute verdict in Python."""
    serp_md5 = compute_md5(serp_summary)
    fallbacks = list(fallback_models if fallback_models is not None else config.GEMINI_FALLBACK_MODELS)
    serp_domains = [
        str(r.get("domain") or "")
        for r in serp_summary.get("organic_results", [])
        if r.get("domain")
    ]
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
            raw_ai = SerpAIClassification.model_validate(envelope["response"])
            if model_used_out is not None:
                model_used_out.append(str((envelope.get("metadata") or {}).get("model") or m))
            return (
                raw_ai,
                apply_audit_guardrails(
                    raw_ai,
                    keyword,
                    monthly_searches=monthly_searches,
                    top_domains=serp_domains or None,
                    review_reasons_out=review_reasons_out,
                ),
                True,
                client,
            )

    prompt = build_serp_audit_prompt(keyword, serp_summary)
    api_key = gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
    used_models: list[str] = []
    raw_ai, active_client = generate_structured_json(
        prompt=prompt,
        schema=SerpAIClassification,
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
        raw_ai.model_dump(),
        metadata={"model": actual_model, "prompt_version": SERP_AUDIT_PROMPT_VERSION},
    )
    guarded = apply_audit_guardrails(
        raw_ai,
        keyword,
        monthly_searches=monthly_searches,
        top_domains=serp_domains or None,
        review_reasons_out=review_reasons_out,
    )
    return raw_ai, guarded, False, active_client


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


def _candidate_demand_key(item: dict[str, Any]) -> tuple[int, float]:
    """Return `(is_measured, demand_value)` sort key descending for candidate selection."""
    for field in ("cross_industry_interest", "normalized_interest", "avg_interest"):
        val = item.get(field)
        if val is not None:
            return (1, float(val))
    return (0, -1.0)


def _select_stratified_for_industry(
    ind_items: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Mix high, medium, and long-tail demand keywords up to `limit` items."""
    if limit <= 0 or len(ind_items) <= limit:
        return list(ind_items)

    ordered = sorted(ind_items, key=_candidate_demand_key, reverse=True)
    measured = [item for item in ordered if _candidate_demand_key(item)[0] == 1]
    unknown = [item for item in ordered if _candidate_demand_key(item)[0] == 0]

    if not measured:
        return unknown[:limit]

    if len(measured) < 3 or limit < 3:
        chosen = measured[:limit]
        if len(chosen) < limit:
            chosen.extend(unknown[: limit - len(chosen)])
        return chosen

    n = len(measured)
    b1 = max(1, n // 3)
    b2 = max(b1 + 1, (2 * n) // 3)
    bands = [
        list(measured[:b1]),      # High demand
        list(measured[b1:b2]),    # Medium demand
        list(measured[b2:]),      # Long-tail demand
    ]

    # Allocate slots round-robin across high, medium, and long-tail bands.
    band_targets = [0, 0, 0]
    for slot in range(min(limit, len(measured))):
        band_targets[slot % 3] += 1

    picked: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    band_offsets = [0, b1, b2]

    for b_idx, (band, target) in enumerate(zip(bands, band_targets)):
        if not band or target <= 0:
            continue
        if target >= len(band):
            chosen_positions = list(range(len(band)))
        elif target == 1:
            chosen_positions = [0]
        else:
            # Spread picks evenly across the band so deep long-tail items are sampled too.
            chosen_positions = [
                round(i * (len(band) - 1) / (target - 1)) for i in range(target)
            ]
        seen_local: set[int] = set()
        for pos in chosen_positions:
            if pos in seen_local:
                continue
            seen_local.add(pos)
            global_idx = band_offsets[b_idx] + pos
            if global_idx not in used_indices:
                used_indices.add(global_idx)
                picked.append(measured[global_idx])

    # Fill any shortfall from rounding/dedup or unknown-demand items.
    for idx, item in enumerate(measured):
        if len(picked) >= limit:
            break
        if idx not in used_indices:
            used_indices.add(idx)
            picked.append(item)
    if len(picked) < limit:
        picked.extend(unknown[: limit - len(picked)])
    return picked[:limit]


def select_candidates_per_industry(
    candidates: list[dict[str, Any]],
    *,
    industry: str = "all",
    max_per_industry: int = config.MAX_SERP_CANDIDATES_PER_INDUSTRY,
    max_candidates: int | None = None,
) -> list[dict[str, Any]]:
    """Select surviving non-stale candidates up to `max_per_industry`, mixing demand tiers."""
    filtered = [
        item
        for item in candidates
        if (industry == "all" or str(item.get("industry") or "general") == industry)
        and not has_stale_year(str(item.get("keyword") or ""))
    ]
    if max_candidates is not None:
        return filtered[:max_candidates] if max_candidates > 0 else filtered

    by_industry: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in filtered:
        by_industry[str(item.get("industry") or "general")].append(item)

    selected: list[dict[str, Any]] = []
    for ind_items in by_industry.values():
        selected.extend(_select_stratified_for_industry(ind_items, max_per_industry))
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
    partial: bool = False,
    stopped_reason: str | None = None,
    stopped_at_keyword: str | None = None,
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

    answer_box_count = sum(1 for item in new_opportunities if item.get("has_answer_box"))
    ai_overview_yes_count = sum(
        1 for item in new_opportunities if item.get("has_ai_overview") == "yes"
    )
    answer_box_warning = bool(new_opportunities) and answer_box_count == 0

    payload: dict[str, Any] = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "industry_filter": industry,
        "max_per_industry_cap": max_per_industry,
        "partial": partial,
        "audited_count": len(merged_opportunities),
        "build_count": sum(1 for item in merged_opportunities if item.get("audit", {}).get("verdict") == "BUILD"),
        "candidate_count": sum(1 for item in merged_opportunities if item.get("audit", {}).get("verdict") == "CANDIDATE"),
        "answer_box_count": answer_box_count,
        "answer_box_warning": answer_box_warning,
        "ai_overview_yes_count": ai_overview_yes_count,
        "serper_cache_hits": serper_cache_hits,
        "serper_calls": serper_calls,
        "gemini_cache_hits": gemini_cache_hits,
        "gemini_calls": gemini_calls,
        "wave2_related_count": len(merged_wave2),
        "wave2_related_path": str(wave2_file),
        "opportunities": merged_opportunities,
    }
    if stopped_reason:
        payload["stopped_reason"] = stopped_reason
    if stopped_at_keyword:
        payload["stopped_at_keyword"] = stopped_at_keyword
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
    gl: str = config.SERPER_GL,
    hl: str = config.SERPER_HL,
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
    quota_stopped_keyword: str | None = None

    gkp_lookup = load_gkp_metrics()

    try:
        for idx, candidate in enumerate(candidates, start=1):
            keyword = candidate["keyword"]
            cand_monthly = candidate.get("monthly_searches")
            if cand_monthly is None:
                cand_monthly = (gkp_lookup.get(str(keyword).strip().lower()) or {}).get("monthly_searches")
            raw_serp, serper_cached = fetch_serper_serp(
                keyword=keyword,
                cache=serper_cache,
                serper_api_key=serper_api_key,
                session=http,
                gl=gl,
                hl=hl,
            )
            if serper_cached:
                serper_cache_hits += 1
            else:
                serper_calls += 1

            serp_summary = extract_serp_summary(raw_serp)
            serp_extras = extract_serp_extras(raw_serp)
            audit_models_used: list[str] = []
            review_reasons: list[str] = []
            try:
                raw_audit, audit, gemini_cached, gemini_client = _audit_serp_with_gemini_raw(
                    keyword=keyword,
                    serp_summary=serp_summary,
                    cache=gemini_cache,
                    gemini_api_key=gemini_api_key,
                    client=gemini_client,
                    client_factory=genai_client_factory,
                    exhausted_models=exhausted_models,
                    model_used_out=audit_models_used,
                    monthly_searches=int(cand_monthly) if cand_monthly is not None else None,
                    review_reasons_out=review_reasons,
                )
            except GeminiDailyQuotaError:
                quota_stopped_keyword = keyword
                print(
                    f"  [Step 3] WARNING: Gemini daily quota (RPD) exhausted at '{keyword}' "
                    f"({len(new_opportunities)}/{len(candidates)} completed). "
                    "Saving progress so the run can be resumed later.",
                    flush=True,
                )
                break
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
            audit_dict["model_used"] = audit_models_used[0] if audit_models_used else config.GEMINI_MODEL
            if review_reasons:
                audit_dict["needs_review"] = True
                audit_dict["review_reasons"] = review_reasons

            new_opportunities.append(
                {
                    **candidate,
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "industry": str(candidate.get("industry") or "general"),
                    "has_answer_box": serp_summary["has_answer_box"],
                    "has_knowledge_graph": serp_summary["has_knowledge_graph"],
                    "has_ai_overview": serp_summary["has_ai_overview"],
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

    final_payload = _flush_stage3_progress(
        out_file=out_file,
        wave2_file=wave2_file,
        new_opportunities=new_opportunities,
        industry=industry,
        max_per_industry=max_per_industry,
        serper_cache_hits=serper_cache_hits,
        serper_calls=serper_calls,
        gemini_cache_hits=gemini_cache_hits,
        gemini_calls=gemini_calls,
        partial=(quota_stopped_keyword is not None),
        stopped_reason="gemini_daily_quota" if quota_stopped_keyword else None,
        stopped_at_keyword=quota_stopped_keyword,
    )
    final_payload["gl"] = gl
    final_payload["hl"] = hl
    atomic_write_json(out_file, final_payload)
    if final_payload.get("answer_box_warning"):
        warn_msg = (
            f"Zero answer boxes found across {len(new_opportunities)} audited SERPs; "
            "this suggests an answer-box detection problem or changed SERP response format."
        )
        print(f"  [Step 3] WARNING: {warn_msg}", flush=True)
        warnings.warn(warn_msg, UserWarning, stacklevel=2)
    return final_payload
