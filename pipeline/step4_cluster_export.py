"""Stage 4: Deduplicate, filter, deterministically score, and build static-page blueprint."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import pandas as pd
from pydantic import BaseModel

import config
from pipeline.step3_serp_audit import (
    compute_competition_score,
    compute_verdict_from_signals,
    detect_brand_serp_signals,
)
from utils.cache import DiskCache, compute_md5
from utils.filters import canonicalize_for_dedup, has_stale_year
from utils.keyword_planner import load_gkp_metrics
from utils.llm import (
    GeminiDailyQuotaError,
    default_genai_client_factory,
    generate_structured_json,
)
from utils.storage import filter_compatible_records

BLUEPRINT_PROMPT_VERSION = "v3"


class BlueprintValidationError(ValueError):
    """Raised when the LLM blueprint omits, duplicates, or invents tool keywords."""


class BlueprintToolPlan(BaseModel):
    """Execution plan for an individual static/pre-rendered micro-tool page."""

    keyword: str
    tool_name: str
    url_slug: str = ""
    page_title: str = ""
    execution_type: Literal["Client-Side", "Oracle-Backend"]
    mvp_scope: str
    differentiator: str


class NicheCluster(BaseModel):
    """A cohesive multi-tool niche website cluster using per-tool static pages."""

    niche_name: str
    site_concept: str
    target_audience: str
    primary_rpm_tier: Literal["High", "Medium", "Low"]
    monetization_strategy: str
    shared_architecture: str
    internal_linking_strategy: str
    tools: list[BlueprintToolPlan]


class SiteBlueprint(BaseModel):
    """Structured blueprint grouping top BUILD tools into cohesive ad-supported hubs."""

    executive_summary: str
    top_recommended_hub: str = ""
    clusters: list[NicheCluster]
    recommended_build_order: list[str]


def _normalize_url_for_dedup(url: str) -> str:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/") or "/"
    return f"{host}{path}"


def _attach_gkp_metrics(
    opportunities: list[dict[str, Any]],
    gkp_lookup: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach imported Google Keyword Planner metrics to matching opportunity records."""
    if not gkp_lookup:
        return [dict(item) for item in opportunities]
    enriched: list[dict[str, Any]] = []
    for item in opportunities:
        copy = dict(item)
        kw = str(copy.get("keyword") or "").strip().lower()
        gkp_row = gkp_lookup.get(kw)
        if gkp_row:
            if copy.get("monthly_searches") is None and gkp_row.get("monthly_searches") is not None:
                copy["monthly_searches"] = gkp_row["monthly_searches"]
                copy["monthly_searches_is_range"] = bool(gkp_row.get("monthly_searches_is_range", False))
            if copy.get("cpc") is None and gkp_row.get("cpc") is not None:
                copy["cpc"] = gkp_row["cpc"]
            if gkp_row.get("currency") and not copy.get("currency"):
                copy["currency"] = gkp_row["currency"]
        enriched.append(copy)
    return enriched


def _extract_top_urls(rec: dict[str, Any], limit: int = 5) -> set[str]:
    """Return normalized URLs from the top `limit` organic SERP results."""
    raw_results = rec.get("organic_results") or []
    if raw_results:
        urls = {
            _normalize_url_for_dedup(str(r.get("link") or r.get("url") or ""))
            for r in raw_results[:limit]
            if isinstance(r, dict) and (r.get("link") or r.get("url"))
        }
        return {u for u in urls if u}
    return {
        _normalize_url_for_dedup(str(u))
        for u in (rec.get("top_urls") or [])[:limit]
        if str(u).strip()
    }


def _extract_demand_fields(rec: dict[str, Any]) -> tuple[float | None, float | None, str | None, int | None]:
    """Extract `(normalized_interest, cross_industry_interest, demand_status, monthly_searches)`."""
    demand_status = rec.get("demand_status")
    norm_raw = rec.get("normalized_interest")
    if norm_raw is None and demand_status != "unknown":
        norm_raw = rec.get("avg_interest")
    norm_val = float(norm_raw) if norm_raw is not None else None

    cross_raw = rec.get("cross_industry_interest")
    if (
        cross_raw is None
        and norm_val is not None
        and demand_status != "unknown"
        and "cross_industry_interest" not in rec
    ):
        cross_raw = norm_val
    cross_val = float(cross_raw) if cross_raw is not None else None
    monthly_val = int(rec["monthly_searches"]) if rec.get("monthly_searches") is not None else None
    return norm_val, cross_val, demand_status, monthly_val


def _compute_opportunity_verdict(rec: dict[str, Any]) -> str:
    """Compute Python verdict for an opportunity record."""
    kw_str = str(rec.get("keyword") or "")
    norm_val, cross_val, demand_status, monthly_val = _extract_demand_fields(rec)
    audit = rec.get("audit")
    if isinstance(audit, dict) and audit:
        comp_score = _resolve_competition_score(audit)
        verdict, _, _, _ = _evaluate_verdict(
            kw_str,
            audit,
            norm_val,
            cross_val,
            demand_status=demand_status,
            competition_score=comp_score,
            monthly_searches=monthly_val,
            top_domains=_extract_item_domains(rec, audit),
        )
        return verdict
    if has_stale_year(kw_str):
        return "SKIP"
    return "BUILD" if monthly_val is not None else "CANDIDATE"


def _extract_item_domains(rec: dict[str, Any], audit: dict[str, Any] | None = None) -> list[str]:
    """Extract top organic domains from organic_results, top_domains, or result_classifications."""
    organic = rec.get("organic_results") or []
    if organic:
        return [
            str(r.get("domain") or urlparse(str(r.get("link") or r.get("url") or "")).netloc).lower()
            for r in organic
            if isinstance(r, dict) and (r.get("domain") or r.get("link") or r.get("url"))
        ]
    if rec.get("top_domains"):
        return [str(d).lower() for d in rec["top_domains"] if str(d).strip()]
    if audit and audit.get("result_classifications"):
        return [
            str(c.get("domain") or "").lower()
            for c in audit["result_classifications"]
            if isinstance(c, dict) and c.get("domain")
        ]
    return []


def flag_verdict_inconsistencies(
    opportunities: list[dict[str, Any]],
    *,
    min_shared_urls: int = 4,
) -> list[dict[str, Any]]:
    """Flag both keywords for review if they share >=4 of top 5 URLs with different verdicts."""
    flagged = [dict(item) for item in opportunities]
    verdicts = [_compute_opportunity_verdict(item) for item in flagged]
    url_sets = [_extract_top_urls(item, limit=5) for item in flagged]

    for i in range(len(flagged)):
        for j in range(i + 1, len(flagged)):
            shared_count = len(url_sets[i] & url_sets[j])
            if shared_count < min_shared_urls:
                continue
            if verdicts[i] == verdicts[j]:
                continue
            kw_i = str(flagged[i].get("keyword") or "")
            kw_j = str(flagged[j].get("keyword") or "")
            reason_i = (
                f"Inconsistent verdict ({verdicts[i]} vs {verdicts[j]}) with "
                f"'{kw_j}' sharing {shared_count}/5 top URLs"
            )
            reason_j = (
                f"Inconsistent verdict ({verdicts[j]} vs {verdicts[i]}) with "
                f"'{kw_i}' sharing {shared_count}/5 top URLs"
            )
            for idx, peer_kw, msg in ((i, kw_j.strip().lower(), reason_i), (j, kw_i.strip().lower(), reason_j)):
                flagged[idx]["needs_review"] = True
                reasons = list(flagged[idx].get("review_reasons") or [])
                if msg not in reasons:
                    reasons.append(msg)
                flagged[idx]["review_reasons"] = reasons
                peers = set(flagged[idx].get("_mismatch_peers") or ())
                peers.add(peer_kw)
                flagged[idx]["_mismatch_peers"] = peers
    return flagged


def merge_duplicate_opportunities(
    opportunities: list[dict[str, Any]],
    url_overlap_threshold: int = 3,
    *,
    skip_merge_on_verdict_mismatch: bool = False,
) -> list[dict[str, Any]]:
    """Merge duplicates comparing ONLY against each group's kept keyword (no chaining).

    Two keywords merge only if the candidate matches the group's kept winner by
    order-preserving canonical form (`to`/`for` kept) OR shares >=3 of 5 SERP URLs.
    """
    n = len(opportunities)
    if n <= 1:
        return [dict(item, variants=list(item.get("variants") or [])) for item in opportunities]

    def _keep_rank(rec: dict[str, Any]) -> tuple[int, float, float, str]:
        kw_str = str(rec.get("keyword") or "")
        norm_val, cross_val, _, monthly_searches = _extract_demand_fields(rec)
        verdict = _compute_opportunity_verdict(rec)
        priority = {
            "BUILD": 4,
            "CANDIDATE": 3,
            "LOW_DEMAND": 2,
            "UNKNOWN_DEMAND": 1,
            "SKIP": 0,
        }.get(verdict, 0)
        primary_demand = (
            float(monthly_searches)
            if monthly_searches is not None
            else (cross_val if cross_val is not None else (norm_val if norm_val is not None else -1.0))
        )
        norm_tie = norm_val if norm_val is not None else -1.0
        return (priority, primary_demand, norm_tie, kw_str)

    ordered = sorted(opportunities, key=_keep_rank, reverse=True)
    groups: list[dict[str, Any]] = []
    for item in ordered:
        kw = str(item.get("keyword") or "")
        kw_clean = kw.strip().lower()
        canon = canonicalize_for_dedup(kw)
        urls = _extract_top_urls(item, limit=5)

        matched_group: dict[str, Any] | None = None
        for grp in groups:
            if skip_merge_on_verdict_mismatch:
                grp_peers = grp["winner"].get("_mismatch_peers") or set()
                if kw_clean in grp_peers:
                    continue
            if canon and canon == grp["canon"]:
                matched_group = grp
                break
            if (
                len(urls) >= url_overlap_threshold
                and len(grp["urls"]) >= url_overlap_threshold
                and len(urls & grp["urls"]) >= url_overlap_threshold
            ):
                matched_group = grp
                break

        if matched_group is None:
            winner = dict(item)
            variants = [
                str(v).strip().lower()
                for v in (winner.get("variants") or [])
                if str(v).strip().lower() and str(v).strip().lower() != kw_clean
            ]
            winner["variants"] = sorted(set(variants))
            groups.append({"winner": winner, "canon": canon, "urls": urls})
        else:
            winner = matched_group["winner"]
            winner_kw = str(winner.get("keyword") or "").strip().lower()
            variants_set = set(winner.get("variants") or [])
            if kw_clean and kw_clean != winner_kw:
                variants_set.add(kw_clean)
            for v in item.get("variants") or []:
                v_clean = str(v).strip().lower()
                if v_clean and v_clean != winner_kw:
                    variants_set.add(v_clean)
            winner["variants"] = sorted(variants_set)
            if item.get("needs_review"):
                winner["needs_review"] = True
            merged_reasons = list(winner.get("review_reasons") or [])
            for r in item.get("review_reasons") or []:
                if r not in merged_reasons:
                    merged_reasons.append(r)
            if merged_reasons:
                winner["review_reasons"] = merged_reasons

    result: list[dict[str, Any]] = []
    for grp in groups:
        w = grp["winner"]
        w.pop("_mismatch_peers", None)
        result.append(w)
    return result


def _resolve_competition_score(audit: dict[str, Any]) -> float:
    classifications = audit.get("result_classifications")
    if isinstance(classifications, list) and classifications:
        normalized_classes: list[dict[str, Any]] = []
        for entry in classifications:
            if not isinstance(entry, dict):
                normalized_classes.append(entry)
                continue
            cat = str(entry.get("category") or "other")
            dom = str(entry.get("domain") or "")
            if cat == "dedicated_tool":
                cat = "big_site_tool" if config.is_big_tool_domain(dom) else "small_site_tool"
            elif cat == "small_site_tool" and config.is_big_tool_domain(dom):
                cat = "big_site_tool"
            normalized_classes.append({**entry, "category": cat})
        return compute_competition_score(normalized_classes)
    if audit.get("competition_score") is not None:
        return float(audit["competition_score"])
    return float(audit.get("weak_serp_score", 0.0))


def _compute_percentile_demand_points(
    demand_val: float | None,
    verdict: str,
    sorted_cohort_demands: list[float] | None,
) -> float:
    """Score demand strictly by percentile rank within its cohort (0..45, uncapped)."""
    if demand_val is None or (isinstance(demand_val, float) and math.isnan(demand_val)):
        return 0.0
    if verdict == "UNKNOWN_DEMAND":
        return 0.0

    if not sorted_cohort_demands:
        # Standalone single-row fallback when invoked directly without cohort context.
        return config.DEMAND_MAX_POINTS if verdict in {"BUILD", "CANDIDATE"} else 0.0

    n = len(sorted_cohort_demands)
    val = float(demand_val)
    less = bisect_left(sorted_cohort_demands, val)
    right = bisect_right(sorted_cohort_demands, val)
    eq = right - less

    if verdict in {"BUILD", "CANDIDATE"}:
        if n <= 1:
            pct = 1.0
        else:
            mid_rank = less + 0.5 * max(0, eq - 1)
            pct = min(1.0, max(0.0, mid_rank / (n - 1)))
    else:
        pct = min(1.0, max(0.0, (less + 0.5 * eq) / n))
    return round(config.DEMAND_MAX_POINTS * pct, 2)


def _resolve_comp_source(audit: dict[str, Any]) -> str:
    """Return data source label for `competition_score`."""
    classifications = audit.get("result_classifications")
    if isinstance(classifications, list) and classifications:
        return "gemini_serp_classification_and_domain_rules"
    if audit.get("competition_score") is not None or audit.get("weak_serp_score") is not None:
        return "legacy_serp_score"
    return "unknown"


def _compute_row_confidence(
    *,
    verdict: str,
    needs_review: bool,
    comp_source: str,
    demand_source: str,
    trend_source: str,
    value_source: str,
    classification_count: int,
) -> str:
    """Classify confidence (`high`, `medium`, `low`) strictly from data completeness & flags."""
    if (
        needs_review
        or verdict == "UNKNOWN_DEMAND"
        or demand_source == "unknown"
        or comp_source == "unknown"
        or (0 < classification_count < 3)
    ):
        return "low"
    if (
        demand_source == "google_keyword_planner"
        and value_source == "google_keyword_planner_cpc"
        and comp_source == "gemini_serp_classification_and_domain_rules"
        and trend_source != "unknown"
    ):
        return "high"
    return "medium"


def _sanitize_single_line(text: str) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _format_one_line_reason(
    *,
    verdict: str,
    comp_score: float,
    monthly_val: int | None,
    demand_source: str,
    cross_val: float | None,
    norm_val: float | None,
    cpc_val: float | None,
    currency: str = "",
    reasons: list[str],
    needs_review: bool,
    review_reasons: list[str],
) -> str:
    """Format a concise single-line explanation of verdict, metrics, and any review flag."""
    demand_metric = cross_val if cross_val is not None else norm_val
    curr_clean = (currency or "").strip().upper()
    if cpc_val is not None:
        cpc_note = (
            f"CPC ${cpc_val:.2f}"
            if curr_clean in {"", "USD", "$", "US$"}
            else f"CPC {cpc_val:.2f} {curr_clean}"
        )
    else:
        cpc_note = "CPC assumed (0 pts)"
    detail = ""
    for r in reasons:
        clean_r = _sanitize_single_line(r)
        if clean_r and "No Google Keyword Planner search volume" not in clean_r:
            detail = clean_r
            break

    if verdict == "BUILD":
        base = f"BUILD: SERP {comp_score:.1f}/10, GKP {monthly_val}/mo, {cpc_note}"
        if detail:
            base += f" ({detail})"
    elif verdict == "CANDIDATE":
        src_tag = "Trends CSV" if demand_source == "trends_csv" else "Trends"
        val_txt = f"{demand_metric:.1f}" if demand_metric is not None else "unknown"
        base = f"CANDIDATE: SERP {comp_score:.1f}/10, {src_tag} {val_txt}, awaiting GKP volume for BUILD"
        if detail:
            base += f" ({detail})"
    elif verdict == "LOW_DEMAND":
        if monthly_val is not None:
            base = f"LOW_DEMAND: GKP {monthly_val}/mo below {config.MIN_BUILD_MONTHLY_SEARCHES}/mo minimum"
        else:
            val_txt = f"{demand_metric:.1f}" if demand_metric is not None else "0.0"
            base = f"LOW_DEMAND: Trends demand ({val_txt}) below threshold"
    elif verdict == "UNKNOWN_DEMAND":
        base = "UNKNOWN_DEMAND: Unreliable/missing Trends benchmark and no GKP volume"
    else:
        skip_why = detail or (_sanitize_single_line(reasons[0]) if reasons else f"SERP {comp_score:.1f}/10 failed checks")
        base = f"SKIP: {skip_why}"

    if needs_review:
        rev_txt = _sanitize_single_line(review_reasons[0]) if review_reasons else "Flagged for manual review"
        base += f" | REVIEW: {rev_txt}"
    return _sanitize_single_line(base)


def compute_score_breakdown(
    row: dict[str, Any],
    build_demands: list[float] | None = None,
    candidate_demands: list[float] | None = None,
    *,
    gkp_fx_to_usd: float | None = None,
) -> dict[str, float]:
    """Compute itemized 0-100 score breakdown: 45 comp + 45 demand + 5 trend + 5 value."""
    comp = row.get("competition_score")
    if comp is None:
        comp = row.get("weak_serp_score", 0.0)
    comp_val = max(0.0, min(10.0, float(comp)))
    comp_points = round((comp_val / 10.0) * config.COMPETITION_MAX_POINTS, 2)

    verdict = str(row.get("verdict", "BUILD"))
    monthly_raw = row.get("monthly_searches")
    has_gkp = monthly_raw is not None and not (isinstance(monthly_raw, float) and math.isnan(monthly_raw))

    if has_gkp:
        demand_float: float | None = max(0.0, float(monthly_raw))
        cohort = build_demands
    else:
        demand_raw = row.get("cross_industry_interest")
        if demand_raw is None and verdict != "UNKNOWN_DEMAND":
            demand_raw = row.get("normalized_interest")
        if demand_raw is None and verdict != "UNKNOWN_DEMAND":
            demand_raw = row.get("avg_interest")
        demand_float = (
            None
            if (demand_raw is None or (isinstance(demand_raw, float) and math.isnan(demand_raw)))
            else max(0.0, float(demand_raw))
        )
        cohort = candidate_demands if candidate_demands is not None else build_demands

    demand_points = round(
        _compute_percentile_demand_points(demand_float, verdict, cohort),
        2,
    )

    trend_slope = str(row.get("trend_slope", "unknown"))
    trend_points = round(float(config.TREND_POINTS.get(trend_slope, 0.0)), 2)

    cpc_raw = row.get("cpc")
    curr_raw = str(row.get("currency") or "USD")
    value_points = round(
        float(
            config.compute_cpc_value_points(
                None
                if (cpc_raw is None or (isinstance(cpc_raw, float) and math.isnan(cpc_raw)))
                else float(cpc_raw),
                currency=curr_raw,
                fx_to_usd=gkp_fx_to_usd,
            )
        ),
        2,
    )

    composite_score = round(comp_points + demand_points + trend_points + value_points, 2)
    return {
        "comp_points": comp_points,
        "demand_points": demand_points,
        "trend_points": trend_points,
        "value_points": value_points,
        "composite_score": composite_score,
    }


def compute_composite_score(
    row: dict[str, Any],
    build_demands: list[float] | None = None,
    candidate_demands: list[float] | None = None,
) -> float:
    """Compute rebalanced 0-100 score: 45 competition + 45 percentile demand + 5 trend + 5 value."""
    return compute_score_breakdown(
        row,
        build_demands=build_demands,
        candidate_demands=candidate_demands,
    )["composite_score"]


def _evaluate_verdict(
    keyword: str,
    audit: dict[str, Any],
    normalized_interest: float | None,
    cross_industry_interest: float | None,
    demand_status: str | None = None,
    competition_score: float | None = None,
    monthly_searches: int | None = None,
    top_domains: list[str] | None = None,
) -> tuple[str, bool, list[str], list[str]]:
    """Compute final verdict and general brand/EMD review flags deterministically in Python."""
    is_nav = bool(audit.get("is_navigational", False))
    reasons = list(audit.get("weakness_reasons", []))
    review_reasons: list[str] = []

    serp_domains = (
        list(top_domains)
        if top_domains is not None
        else _extract_item_domains({}, audit)
    )
    dominant_root, dominant_count, emd_roots = detect_brand_serp_signals(keyword, serp_domains)
    if dominant_root is not None:
        is_nav = True
        msg = f"Brand concentration: '{dominant_root}' holds {dominant_count}/5 top results"
        if msg not in reasons:
            reasons.append(msg)
    if emd_roots:
        emd_msg = f"Exact-match domain in top 5 ({', '.join(emd_roots)}) - verify not a brand"
        review_reasons.append(emd_msg)

    has_classes = bool(audit.get("result_classifications")) or competition_score is not None
    verdict = compute_verdict_from_signals(
        keyword=keyword,
        has_clear_tool_intent=bool(audit.get("has_clear_tool_intent", True)),
        is_navigational=is_nav,
        google_widget_blocks_clicks=bool(audit.get("google_widget_blocks_clicks", False)),
        answered_by_one_line_fact=bool(audit.get("answered_by_one_line_fact", False)),
        competition_score=competition_score,
        has_classifications=has_classes,
        monthly_searches=monthly_searches,
        normalized_interest=normalized_interest,
        cross_industry_interest=cross_industry_interest,
        demand_status=demand_status,
        evaluate_trends_demand=True,
        reasons_out=reasons,
    )
    return verdict, is_nav, reasons, review_reasons


def rank_opportunities_dataframe(
    opportunities: list[dict[str, Any]],
    *,
    expected_schema_version: int | None = config.DATA_SCHEMA_VERSION,
    gkp_data: dict[str, dict[str, Any]] | None = None,
    gkp_path: Path | None = None,
    gkp_fx_to_usd: float | None = None,
) -> pd.DataFrame:
    """Deduplicate, exclude outdated schema rows, percentile-score, and rank opportunities."""
    columns = [
        "rank",
        "keyword",
        "variants",
        "industry",
        "verdict",
        "confidence",
        "composite_score",
        "comp_points",
        "demand_points",
        "trend_points",
        "value_points",
        "reason",
        "has_clear_tool_intent",
        "is_navigational",
        "answered_by_one_line_fact",
        "competition_score",
        "comp_source",
        "monthly_searches",
        "demand_source",
        "cpc",
        "currency",
        "value_source",
        "estimated_rpm_tier",
        "execution_type",
        "google_widget_blocks_clicks",
        "normalized_interest",
        "cross_industry_interest",
        "avg_interest",
        "peak_interest",
        "trend_slope",
        "trend_slope_value",
        "trend_source",
        "has_answer_box",
        "has_knowledge_graph",
        "has_ai_overview",
        "needs_review",
        "review_reason",
        "weakness_reasons",
        "top_domains",
        "seed",
        "modifier",
    ]
    compatible_opps, excluded_count = filter_compatible_records(
        opportunities, expected_schema_version=expected_schema_version
    )
    if excluded_count > 0:
        print(
            f"[Step 4] Excluded {excluded_count} outdated opportunity row(s) "
            f"(expected schema_version={expected_schema_version}).",
            flush=True,
        )
    if not compatible_opps:
        return pd.DataFrame(columns=columns)

    gkp_lookup = gkp_data if gkp_data is not None else load_gkp_metrics(gkp_path)
    enriched_opps = _attach_gkp_metrics(compatible_opps, gkp_lookup)
    flagged_opps = flag_verdict_inconsistencies(enriched_opps)
    deduped = merge_duplicate_opportunities(flagged_opps, skip_merge_on_verdict_mismatch=True)
    verdict_priority_map = {
        "BUILD": 4,
        "CANDIDATE": 3,
        "LOW_DEMAND": 2,
        "UNKNOWN_DEMAND": 1,
        "SKIP": 0,
    }
    rows: list[dict[str, Any]] = []

    for item in deduped:
        audit = item.get("audit", {})
        keyword = str(item.get("keyword") or "")
        industry = str(item.get("industry") or "general")
        demand_status = item.get("demand_status")

        norm_raw = item.get("normalized_interest")
        if norm_raw is None and demand_status != "unknown":
            norm_raw = item.get("avg_interest")
        norm_val = float(norm_raw) if norm_raw is not None else None

        cross_raw = item.get("cross_industry_interest")
        if cross_raw is None and norm_val is not None and demand_status != "unknown":
            if "cross_industry_interest" not in item:
                cross_raw = norm_val
        cross_val = float(cross_raw) if cross_raw is not None else None

        avg_raw = item.get("avg_interest")
        avg_val = float(avg_raw) if avg_raw is not None else None

        monthly_raw = item.get("monthly_searches")
        monthly_val = int(monthly_raw) if monthly_raw is not None else None
        cpc_raw = item.get("cpc")
        cpc_val = float(cpc_raw) if cpc_raw is not None else None
        currency_str = str(item.get("currency") or "").strip().upper()

        raw_demand_src = str(item.get("demand_source") or "")
        if monthly_val is not None:
            demand_source = (
                "gkp_range" if item.get("monthly_searches_is_range") else "google_keyword_planner"
            )
        elif cross_val is not None and demand_status != "unknown":
            demand_source = "trends_csv" if raw_demand_src == "trends_csv" else "google_trends"
        else:
            demand_source = "unknown"

        comp_score = _resolve_competition_score(audit)
        comp_source = _resolve_comp_source(audit)
        verdict, is_nav, reasons, brand_review_reasons = _evaluate_verdict(
            keyword,
            audit,
            norm_val,
            cross_val,
            demand_status=demand_status,
            competition_score=comp_score,
            monthly_searches=monthly_val,
            top_domains=_extract_item_domains(item, audit),
        )
        if cpc_val is not None:
            eff_currency = currency_str or "USD"
            rpm_tier = config.classify_cpc_value_tier(
                cpc_val,
                currency=eff_currency,
                fx_to_usd=gkp_fx_to_usd,
            )
            if eff_currency in {"USD", "$", "US$"}:
                value_source = "google_keyword_planner_cpc"
            elif gkp_fx_to_usd is not None and gkp_fx_to_usd > 0:
                value_source = "google_keyword_planner_cpc_converted"
            else:
                value_source = f"google_keyword_planner_cpc_{eff_currency.lower()}_unconverted"
        else:
            eff_currency = currency_str
            rpm_tier = "assumed"
            value_source = "assumed"

        trend_slope_val = str(item.get("trend_slope") or "unknown")
        if trend_slope_val == "unknown":
            trend_source = "unknown"
        elif raw_demand_src == "trends_csv":
            trend_source = "trends_csv_52w"
        else:
            trend_source = "google_trends_52w"

        merged_review_reasons = list(
            dict.fromkeys(
                [
                    *(item.get("review_reasons") or []),
                    *(audit.get("review_reasons") or []),
                    *brand_review_reasons,
                ]
            )
        )
        needs_review_flag = bool(
            item.get("needs_review", False)
            or audit.get("needs_review", False)
            or merged_review_reasons
        )
        classification_list = audit.get("result_classifications")
        classification_count = (
            len(classification_list) if isinstance(classification_list, list) else 0
        )
        confidence = _compute_row_confidence(
            verdict=verdict,
            needs_review=needs_review_flag,
            comp_source=comp_source,
            demand_source=demand_source,
            trend_source=trend_source,
            value_source=value_source,
            classification_count=classification_count,
        )
        one_line_reason = _format_one_line_reason(
            verdict=verdict,
            comp_score=comp_score,
            monthly_val=monthly_val,
            demand_source=demand_source,
            cross_val=cross_val,
            norm_val=norm_val,
            cpc_val=cpc_val,
            currency=eff_currency,
            reasons=reasons,
            needs_review=needs_review_flag,
            review_reasons=merged_review_reasons,
        )
        flat = {
            "keyword": keyword,
            "variants": " | ".join(item.get("variants") or []),
            "industry": industry,
            "verdict": verdict,
            "confidence": confidence,
            "reason": one_line_reason,
            "has_clear_tool_intent": bool(audit.get("has_clear_tool_intent", True)),
            "is_navigational": is_nav,
            "answered_by_one_line_fact": bool(audit.get("answered_by_one_line_fact", False)),
            "competition_score": comp_score,
            "comp_source": comp_source,
            "monthly_searches": monthly_val,
            "cpc": cpc_val,
            "currency": eff_currency,
            "demand_source": demand_source,
            "value_source": value_source,
            "estimated_rpm_tier": rpm_tier,
            "execution_type": audit.get("execution_type", "Oracle-Backend"),
            "google_widget_blocks_clicks": bool(audit.get("google_widget_blocks_clicks", False)),
            "normalized_interest": norm_val,
            "cross_industry_interest": cross_val,
            "avg_interest": avg_val,
            "peak_interest": float(item.get("peak_interest", 0.0)),
            "trend_slope": trend_slope_val,
            "trend_slope_value": float(item.get("trend_slope_value", 0.0)),
            "trend_source": trend_source,
            "has_answer_box": bool(item.get("has_answer_box", False)),
            "has_knowledge_graph": bool(item.get("has_knowledge_graph", False)),
            "has_ai_overview": str(item.get("has_ai_overview") or "unknown").lower()
            if str(item.get("has_ai_overview") or "unknown").lower() in {"yes", "no", "unknown"}
            else "unknown",
            "needs_review": needs_review_flag,
            "review_reason": " | ".join(merged_review_reasons),
            "weakness_reasons": " | ".join(reasons),
            "top_domains": " | ".join(item.get("top_domains", [])),
            "seed": item.get("seed", ""),
            "modifier": item.get("modifier", ""),
            "_verdict_priority": verdict_priority_map.get(verdict, 0),
            "_sort_demand": float(monthly_val) if monthly_val is not None else (cross_val if cross_val is not None else -1.0),
        }
        rows.append(flat)

    sorted_build_demands = sorted(
        float(r["monthly_searches"])
        for r in rows
        if r["verdict"] == "BUILD" and r["monthly_searches"] is not None
    )
    sorted_candidate_demands = sorted(
        float(r["cross_industry_interest"])
        for r in rows
        if r["verdict"] == "CANDIDATE"
        and r["monthly_searches"] is None
        and r["cross_industry_interest"] is not None
    )
    for flat in rows:
        flat.update(
            compute_score_breakdown(
                flat,
                build_demands=sorted_build_demands,
                candidate_demands=sorted_candidate_demands,
                gkp_fx_to_usd=gkp_fx_to_usd,
            )
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["_verdict_priority", "composite_score", "competition_score", "_sort_demand"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df = df.drop(columns=["_verdict_priority", "_sort_demand"])
    return df[columns]


def build_blueprint_prompt(top_tools: list[dict[str, Any]]) -> str:
    """Build prompt enforcing ad-supported sites, per-tool static pages, and 1-to-1 coverage."""
    tools_json = json.dumps(top_tools, indent=2, ensure_ascii=False)
    return (
        "You are a micro-SaaS & programmatic SEO portfolio architect.\n"
        "Group ALL provided BUILD micro-tools into cohesive single-domain niche website hubs (3-8 hubs).\n"
        "STRICT RULES:\n"
        "1. MONETIZATION: All sites will be monetized with display ads (ad-supported). NEVER claim or propose "
        "'ad-free' or 'no ads' as a differentiator.\n"
        "2. ARCHITECTURE: NEVER recommend a single-page application (SPA). Require a separate static or pre-rendered "
        "HTML page per micro-tool, each with its own dedicated `url_slug`, SEO `page_title`, and on-page explanation/FAQ.\n"
        "3. DATA GROUNDING: Every tool's `differentiator` MUST cite ONLY observed weaknesses in `weakness_reasons` "
        "and `top_domains` from the JSON below. Never invent search volume, traffic, or unverified claims.\n"
        "4. COMPLETE 1-TO-1 COVERAGE: Every `keyword` in the input JSON MUST appear in EXACTLY ONE cluster's `tools` list. "
        "Do NOT omit, duplicate, rename, or invent any keywords.\n"
        "5. Set `top_recommended_hub` to the single #1 overall hub to build first and explain why in `executive_summary`.\n\n"
        f"Top Tools Data:\n{tools_json}\n"
    )


def validate_blueprint_tools(
    blueprint: SiteBlueprint,
    top_tools: list[dict[str, Any]],
) -> None:
    """Verify every input keyword appears exactly once in `blueprint` (fail loudly if not)."""
    expected = [str(row["keyword"]).strip().lower() for row in top_tools]
    returned = [
        str(tool.keyword).strip().lower()
        for cluster in blueprint.clusters
        for tool in cluster.tools
    ]

    if len(returned) != len(set(returned)):
        seen: set[str] = set()
        dups = [kw for kw in returned if kw in seen or seen.add(kw)]
        raise BlueprintValidationError(f"Blueprint contains duplicate tool keywords: {dups}")

    expected_set = set(expected)
    returned_set = set(returned)
    missing = sorted(expected_set - returned_set)
    extra = sorted(returned_set - expected_set)
    if missing or extra:
        raise BlueprintValidationError(
            f"Blueprint keyword mismatch — missing={missing}, extra={extra}"
        )


def generate_site_blueprint(
    top_tools: list[dict[str, Any]],
    cache: DiskCache,
    gemini_api_key: str | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    model_name: str = config.GEMINI_MODEL,
    model_used_out: list[str] | None = None,
) -> tuple[SiteBlueprint, bool]:
    """Cluster top BUILD tools into cohesive ad-supported hubs and validate 1-to-1 coverage."""
    if not top_tools:
        if model_used_out is not None:
            model_used_out.append("none")
        return (
            SiteBlueprint(
                executive_summary="No audited BUILD tools met the demand threshold to build a site blueprint.",
                top_recommended_hub="",
                clusters=[],
                recommended_build_order=[],
            ),
            True,
        )

    payload_md5 = compute_md5(top_tools)
    for m in dict.fromkeys([model_name, *config.GEMINI_FALLBACK_MODELS]):
        envelope = cache.get_envelope(
            {
                "model": m,
                "prompt_version": BLUEPRINT_PROMPT_VERSION,
                "tools_md5": payload_md5,
            }
        )
        if isinstance(envelope, dict) and isinstance(envelope.get("response"), dict):
            blueprint = SiteBlueprint.model_validate(envelope["response"])
            validate_blueprint_tools(blueprint, top_tools)
            if model_used_out is not None:
                model_used_out.append(str((envelope.get("metadata") or {}).get("model") or m))
            return blueprint, True

    prompt = build_blueprint_prompt(top_tools)
    api_key = gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
    used_models: list[str] = []
    blueprint, active_client = generate_structured_json(
        prompt=prompt,
        schema=SiteBlueprint,
        model_name=model_name,
        temperature=0.2,
        api_key=api_key,
        client=client,
        client_factory=client_factory,
        fallback_models=config.GEMINI_FALLBACK_MODELS,
        used_model_out=used_models,
    )

    try:
        validate_blueprint_tools(blueprint, top_tools)
    except BlueprintValidationError as first_err:
        retry_prompt = (
            f"{prompt}\n\n"
            f"CORRECTION REQUIRED: Your previous response failed 1-to-1 tool validation ({first_err}). "
            "Return a corrected blueprint containing EVERY input keyword EXACTLY ONCE with no omissions, duplicates, or extra keywords."
        )
        used_models.clear()
        blueprint, active_client = generate_structured_json(
            prompt=retry_prompt,
            schema=SiteBlueprint,
            model_name=model_name,
            temperature=0.1,
            api_key=api_key,
            client=active_client,
            client_factory=client_factory,
            fallback_models=config.GEMINI_FALLBACK_MODELS,
            used_model_out=used_models,
        )
        validate_blueprint_tools(blueprint, top_tools)

    actual_model = used_models[-1] if used_models else model_name
    if model_used_out is not None:
        model_used_out.append(actual_model)
    cache.set(
        {
            "model": actual_model,
            "prompt_version": BLUEPRINT_PROMPT_VERSION,
            "tools_md5": payload_md5,
        },
        blueprint.model_dump(),
        metadata={"model": actual_model, "prompt_version": BLUEPRINT_PROMPT_VERSION},
    )
    return blueprint, False


def _fmt_opt_float(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "unknown"
    return f"{float(val):.1f}"


def render_blueprint_markdown(
    top_df: pd.DataFrame,
    blueprint: SiteBlueprint,
    total_audited: int,
) -> str:
    """Render ranked top BUILD tools + validated static-page hubs into Markdown."""
    lines: list[str] = [
        "# SEO Micro-Tool Portfolio & Site Blueprint",
        "",
        f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
        f"Audited candidates: {total_audited} | Blueprint tools: {len(top_df)}_",
        "",
        "> **Metric Grounding Note:** Demand metrics (`normalized_interest`, `cross_industry_interest`, "
        "`avg_interest`, `trend_slope`) are computed from Google Trends 5-year US data (52w vs 52w, "
        "benchmarked per industry and scaled to a shared anchor), and organic SERPs/widgets come from Serper.dev. "
        "**Competition (`competition_score`) and intent/navigational flags are derived from Gemini model "
        "classifications of each SERP result, not measured traffic or backlink difficulty.** "
        "**Value (`estimated_rpm_tier`) uses measured Google Keyword Planner CPC when available; otherwise it is marked `'assumed'` and earns 0 points.**",
        "",
        "## Executive Summary",
        "",
        blueprint.executive_summary,
        "",
    ]

    if blueprint.top_recommended_hub:
        lines.extend(
            [
                f"**#1 Recommended Hub to Build First:** {blueprint.top_recommended_hub}",
                "",
            ]
        )

    lines.extend(
        [
            "## Top Ranked BUILD Micro-Tools",
            "",
            "| Rank | Keyword | Industry | Score | Comp | Norm Interest | Global Interest | Trend | RPM (Assumed) | Execution |",
            "|---:|---|---|---:|---:|---:|---:|---|---|---|",
        ]
    )

    if top_df.empty:
        lines.append("| — | _No BUILD-verdict tools available_ | — | — | — | — | — | — | — | — |")
    else:
        for _, row in top_df.iterrows():
            lines.append(
                f"| {int(row['rank'])} | `{row['keyword']}` | {row.get('industry', 'general')} | "
                f"{row['composite_score']:.2f} | {float(row['competition_score']):.1f}/10 | "
                f"{_fmt_opt_float(row.get('normalized_interest'))} | "
                f"{_fmt_opt_float(row.get('cross_industry_interest'))} | "
                f"{row['trend_slope']} | {row['estimated_rpm_tier']} | {row['execution_type']} |"
            )

    lines.extend(["", "## Cohesive Niche Site Clusters (Ad-Supported, Static Pages)", ""])
    if not blueprint.clusters:
        lines.append("_No clusters generated._")
    else:
        for idx, cluster in enumerate(blueprint.clusters, start=1):
            lines.extend(
                [
                    f"### {idx}. {cluster.niche_name}",
                    "",
                    f"- **Site Concept:** {cluster.site_concept}",
                    f"- **Target Audience:** {cluster.target_audience}",
                    f"- **Primary RPM Tier (Assumed):** {cluster.primary_rpm_tier}",
                    f"- **Monetization Strategy:** {cluster.monetization_strategy}",
                    f"- **Shared Architecture:** {cluster.shared_architecture}",
                    f"- **Internal Linking Strategy:** {cluster.internal_linking_strategy}",
                    "",
                    "#### Included Static Tool Pages",
                    "",
                ]
            )
            for tool in cluster.tools:
                url_part = f" `{tool.url_slug}`" if tool.url_slug else ""
                title_part = f" | _{tool.page_title}_" if tool.page_title else ""
                lines.append(
                    f"- **{tool.tool_name}** (`{tool.keyword}`{url_part}{title_part} — _{tool.execution_type}_): "
                    f"{tool.mvp_scope} **Differentiator:** {tool.differentiator}"
                )
            lines.append("")

    if blueprint.recommended_build_order:
        lines.extend(["## Recommended Build Order", ""])
        for step_num, item in enumerate(blueprint.recommended_build_order, start=1):
            lines.append(f"{step_num}. {item}")
        lines.append("")

    return "\n".join(lines)


def _load_audited_opportunities(
    input_path: Path,
    industry: str = "all",
) -> list[dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 3 output not found at {input_path}. Run step 3 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    opps = list(data.get("opportunities", [])) if isinstance(data, dict) else list(data)
    if industry == "all":
        return opps
    return [o for o in opps if str(o.get("industry") or "general") == industry]


def run_cluster_and_export(
    input_path: Path | None = None,
    csv_output_path: Path | None = None,
    blueprint_output_path: Path | None = None,
    cache_dir: Path | None = None,
    industry: str = "all",
    top_n: int = config.TOP_BLUEPRINT_COUNT,
    gemini_api_key: str | None = None,
    genai_client_factory: Callable[[str], Any] = default_genai_client_factory,
    gkp_path: Path | None = None,
    gkp_data: dict[str, dict[str, Any]] | None = None,
    gkp_fx_to_usd: float | None = None,
) -> dict[str, Any]:
    """Run Stage 4 deduplication, ranking, CSV export, and validated blueprint generation.

    Always preserves all industries in `winning_tools.csv` (even when `industry != 'all'`).
    """
    in_file = Path(input_path or config.AUDITED_OPPORTUNITIES_PATH)
    csv_file = Path(csv_output_path or config.WINNING_TOOLS_CSV_PATH)
    md_file = Path(blueprint_output_path or config.SITE_BLUEPRINT_MD_PATH)
    blueprint_cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="blueprint")

    # Load all industries from audited file so CSV preserves every industry cleanly.
    all_opportunities = _load_audited_opportunities(in_file, industry="all")
    compatible_opps, excluded_outdated_count = filter_compatible_records(
        all_opportunities, expected_schema_version=config.DATA_SCHEMA_VERSION
    )
    if excluded_outdated_count > 0:
        print(
            f"[Step 4] Excluded {excluded_outdated_count} outdated opportunity row(s) "
            f"(expected schema_version={config.DATA_SCHEMA_VERSION}).",
            flush=True,
        )
    if not compatible_opps:
        print(
            "[Step 4] No compatible opportunity rows found; stopping without writing output.",
            flush=True,
        )
        return {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "stopped": True,
            "stopped_reason": "no_compatible_rows",
            "total_ranked": 0,
            "excluded_outdated_count": excluded_outdated_count,
            "total_build": 0,
            "total_candidate": 0,
            "total_low_demand": 0,
            "total_unknown_demand": 0,
            "top_blueprint_count": 0,
            "cluster_count": 0,
            "top_recommended_hub": "",
            "blueprint_model": "none",
            "blueprint_cache_hit": False,
            "csv_path": None,
            "blueprint_path": None,
        }

    ranked_df = rank_opportunities_dataframe(
        compatible_opps,
        expected_schema_version=config.DATA_SCHEMA_VERSION,
        gkp_data=gkp_data,
        gkp_path=gkp_path,
        gkp_fx_to_usd=gkp_fx_to_usd,
    )

    csv_file.parent.mkdir(parents=True, exist_ok=True)
    ranked_df.to_csv(csv_file, index=False, encoding="utf-8")

    scoped_df = (
        ranked_df
        if industry == "all"
        else ranked_df[ranked_df["industry"] == industry].copy()
    )
    build_df = scoped_df[scoped_df["verdict"] == "BUILD"]
    candidate_df = scoped_df[scoped_df["verdict"] == "CANDIDATE"]
    top_df = build_df.head(top_n).copy()
    top_tools_payload = top_df.to_dict(orient="records")
    bp_models_used: list[str] = []
    try:
        blueprint, blueprint_cached = generate_site_blueprint(
            top_tools=top_tools_payload,
            cache=blueprint_cache,
            gemini_api_key=gemini_api_key,
            client_factory=genai_client_factory,
            model_used_out=bp_models_used,
        )
    except GeminiDailyQuotaError:
        print(
            f"[Step 4] WARNING: Gemini daily quota exhausted while generating blueprint. "
            f"CSV progress saved to {csv_file}; re-run `--step 4` later to resume blueprint.",
            flush=True,
        )
        return {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "partial": True,
            "stopped_reason": "gemini_daily_quota",
            "total_ranked": len(ranked_df),
            "excluded_outdated_count": excluded_outdated_count,
            "total_build": len(build_df),
            "total_candidate": len(candidate_df),
            "total_low_demand": int((ranked_df["verdict"] == "LOW_DEMAND").sum()),
            "total_unknown_demand": int((ranked_df["verdict"] == "UNKNOWN_DEMAND").sum()),
            "top_blueprint_count": 0,
            "cluster_count": 0,
            "top_recommended_hub": "",
            "blueprint_model": "none",
            "blueprint_cache_hit": False,
            "csv_path": str(csv_file),
            "blueprint_path": None,
        }

    markdown = render_blueprint_markdown(
        top_df=top_df,
        blueprint=blueprint,
        total_audited=len(ranked_df),
    )
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text(markdown, encoding="utf-8")

    return {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "total_ranked": len(ranked_df),
        "excluded_outdated_count": excluded_outdated_count,
        "total_build": len(build_df),
        "total_candidate": len(candidate_df),
        "total_low_demand": int((ranked_df["verdict"] == "LOW_DEMAND").sum()),
        "total_unknown_demand": int((ranked_df["verdict"] == "UNKNOWN_DEMAND").sum()),
        "top_blueprint_count": len(top_df),
        "cluster_count": len(blueprint.clusters),
        "top_recommended_hub": blueprint.top_recommended_hub,
        "blueprint_model": bp_models_used[0] if bp_models_used else config.GEMINI_MODEL,
        "blueprint_cache_hit": blueprint_cached,
        "csv_path": str(csv_file),
        "blueprint_path": str(md_file),
    }
