"""Turn audited keywords into ranked, explained build decisions."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import config
from pipeline.feedback import compute_calibration, load_gsc, measured_click_share
from pipeline.report import render_report
from pipeline.serp_audit import align_classifications, correct_page_types, find_dominant_domain, select_audit_candidates
from pipeline.triage import triage_keywords
from pipeline.volume import load_audited, volume_range
from utils.domain_rank import DomainRanks, load_domain_ranks
from utils.filters import canonicalize_for_dedup, has_stale_year, is_google_native_tool
from utils.fx import get_fx_to_usd
from utils.gkp import load_gkp_lookup, normalize_gkp_keyword
from utils.scoring import (
    combine_trend,
    compute_difficulty,
    estimate_revenue,
    likely_click_share,
    opportunity_score,
)
from utils.storage import atomic_write_text, load_json

VERDICT_ORDER = {"BUILD": 0, "REVIEW": 1, "TOO_HARD": 2, "NEEDS_VOLUME": 3, "LOW_DEMAND": 4, "SKIP": 5}

CSV_COLUMNS = [
    "rank",
    "keyword",
    "verdict",
    "score",
    "reason",
    "topic",
    "volume_low",
    "volume_likely",
    "volume_high",
    "volume_is_range",
    "difficulty",
    "revenue_low",
    "revenue_likely",
    "revenue_high",
    "clicks_low",
    "clicks_likely",
    "clicks_high",
    "cpc_usd",
    "trend",
    "peak_months",
    "tools_in_top10",
    "weak_tool_sites",
    "forums_in_top10",
    "authority",
    "saturation",
    "risks",
    "needs_server",
    "variants",
    "companions",
    "gsc_position",
    "gsc_clicks",
    "top_domains",
    "industry",
]


def decide_verdict(
    *,
    audit: dict[str, Any],
    dominant_domain: str | None,
    stale: bool,
    medical: bool,
    volume: tuple[int, int, int] | None,
    difficulty: float | None,
    is_tool_query: bool = True,
) -> tuple[str, str]:
    """Return `(verdict, reason)`. The first matching rule wins."""
    if stale:
        return "SKIP", "Names a past year"
    if not audit.get("has_clear_tool_intent", False) or not is_tool_query:
        return "SKIP", "Searchers are not looking for a tool"
    if dominant_domain:
        return "SKIP", f"Brand search: {dominant_domain} holds most of the top 5"
    if audit.get("is_navigational"):
        return "SKIP", "Searchers want one specific site"
    if audit.get("answered_by_one_line_fact"):
        return "SKIP", "A one-line fact answers it"
    if volume is None:
        return "NEEDS_VOLUME", "No Keyword Planner volume yet"
    if volume[0] < config.MIN_MONTHLY_SEARCHES:
        return "LOW_DEMAND", f"May be under {config.MIN_MONTHLY_SEARCHES} searches/month"
    if difficulty is None:
        return "REVIEW", "Results page has no usable results"
    if difficulty > config.MAX_BUILD_DIFFICULTY:
        return "TOO_HARD", f"Difficulty {difficulty:.0f}/100: strong sites own page one"
    if medical:
        return "REVIEW", "Medical topic: needs expert-checked content to rank and be safe"
    return "BUILD", ""


def _top_urls(row: dict[str, Any]) -> set[str]:
    return {
        str(r.get("link") or "").split("?")[0].rstrip("/").lower()
        for r in (row.get("organic_results") or [])[:5]
        if r.get("link")
    }


def _reverse_conversion(keyword: str) -> str | None:
    """Return "b to a" for "a to b"."""
    left, separator, right = keyword.partition(" to ")
    return f"{right} to {left}" if separator and left and right else None


def group_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold keywords one page can serve into their strongest keyword.

    Google showing 3+ of the same top 5 pages for two searches is the evidence that one page is enough.
    Skipped keywords never join a group, so they cannot inherit or donate volume.
    """
    kept: list[dict[str, Any]] = []
    for row in rows:
        row = {**row, "variants": []}
        target = None
        if row["verdict"] != "SKIP":
            canonical = canonicalize_for_dedup(row["keyword"])
            for other in kept:
                if other["verdict"] == "SKIP":
                    continue
                # A medical keyword inside a BUILD page would lose its warning and lend its searches.
                if row["verdict"] == "REVIEW" and other["verdict"] != "REVIEW":
                    continue
                same_words = canonicalize_for_dedup(other["keyword"]) == canonical
                if same_words or len(row["_urls"] & other["_urls"]) >= 3:
                    target = other
                    break
        if target is None:
            kept.append(row)
            continue
        target["variants"].append(row["keyword"])
        # Ranking for "anagram generator" does not win the searches of a too-hard "anagram solver".
        winnable = row["verdict"] != "TOO_HARD" or target["verdict"] == "TOO_HARD"
        if winnable and target["_volume"] and row["_volume"]:
            low, likely, high = target["_volume"]
            # Planner often reports the same searches under each variant, so only the optimistic
            # end assumes the volumes add up.
            target["_volume"] = (
                max(low, row["_volume"][0]),
                max(likely, row["_volume"][1]),
                high + row["_volume"][2],
            )
    return kept


def build_rows(
    workspace: config.Workspace,
    *,
    ranks: DomainRanks,
    labels: dict[str, dict[str, Any]],
    fx_override: float | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Compute every metric for every audited keyword. Returns `(rows, calibration)`."""
    gkp = load_gkp_lookup(workspace.gkp)
    trends = load_json(workspace.trends, {}).get("keywords", {})
    gsc = load_gsc(workspace)
    fx_rates: dict[str, float | None] = {}
    rows: list[dict[str, Any]] = []
    calibration_pairs: list[tuple[float, float]] = []

    for item in load_audited(workspace):
        keyword = normalize_gkp_keyword(item["keyword"])
        audit = item.get("audit") or {}
        label = labels[keyword]
        entry = gkp.get(keyword) or {}
        volume = volume_range(entry)
        organic = item.get("organic_results") or []
        competition = compute_difficulty(
            correct_page_types(
                keyword, organic, align_classifications(organic, audit.get("result_classifications") or [])
            ),
            ranks,
        )
        verdict, reason = decide_verdict(
            audit=audit,
            dominant_domain=find_dominant_domain(organic),
            stale=has_stale_year(keyword),
            medical=label["is_medical"],
            volume=volume,
            difficulty=competition["difficulty"],
            # Rules only know a list of tool words, so only Gemini's "not a tool" may reject.
            is_tool_query=label["is_tool_query"] or label.get("triage_source") == "rules",
        )

        currency = str(entry.get("currency") or "")
        if currency not in fx_rates:
            is_foreign = currency.upper() not in {"", "USD"}
            fx_rates[currency] = (
                fx_override if fx_override and is_foreign else get_fx_to_usd(currency, config.CACHE_DIR)[0]
            )
        rate = fx_rates[currency]
        cpc = entry.get("cpc")
        cpc_usd = round(cpc * rate, 2) if cpc is not None and rate else None

        trend_row = trends.get(keyword) or {}
        # Rows audited before the rebuild carry a direction from the old batched Trends step.
        direction = trend_row.get("trend") or str(item.get("trend_slope") or "unknown")
        trend = combine_trend(
            direction,
            entry.get("yoy_change_pct"),
            is_bucketed=bool(entry.get("monthly_searches_is_range")),
        )

        native = is_google_native_tool(keyword)
        widget = bool(audit.get("google_widget_blocks_clicks"))
        risks = []
        if native:
            risks.append("Google has its own tool")
        elif widget:
            risks.append("Google may answer directly")
        if label["is_medical"]:
            risks.append("medical")
        elif label["topic"] in {"fintech_freelance", "realestate_finance"}:
            risks.append("financial: accuracy matters")
        if label["brand"]:
            risks.append(f"brand name: {label['brand']}")
        if trend in {"declining", "maybe declining", "conflicting"}:
            risks.append(f"trend {trend}")

        gsc_row = gsc.get(keyword)
        share = measured_click_share(gsc_row)
        if share is not None and competition["difficulty"] is not None:
            calibration_pairs.append((share, likely_click_share(competition["difficulty"])))

        rows.append(
            {
                "keyword": keyword,
                "verdict": verdict,
                "reason": reason,
                "topic": label["topic"],
                "industry": str(item.get("industry") or "general"),
                "volume_is_range": bool(entry.get("monthly_searches_is_range")),
                **competition,
                "cpc_usd": cpc_usd,
                "trend": trend,
                "peak_months": trend_row.get("peak_months") or [],
                "risks": risks,
                "needs_server": label["needs_server"] or audit.get("execution_type") == "Oracle-Backend",
                "gsc_position": gsc_row["position"] if gsc_row else None,
                "gsc_clicks": gsc_row["clicks"] if gsc_row else None,
                "top_domains": [str(r.get("domain") or "") for r in organic[:5]],
                "questions": item.get("people_also_ask") or [],
                "weaknesses": audit.get("weakness_reasons") or [],
                "_volume": volume,
                "_urls": _top_urls(item),
                "_click_factor": (
                    config.GOOGLE_NATIVE_TOOL_FACTOR
                    if native
                    else config.GOOGLE_WIDGET_RISK_FACTOR if widget else 1.0
                ),
                "_measured_share": share,
            }
        )

    rows.sort(key=lambda r: (VERDICT_ORDER[r["verdict"]], -(r["_volume"] or (0, 0, 0))[1], r["keyword"]))
    return group_rows(rows), compute_calibration(calibration_pairs)


def score_rows(rows: list[dict[str, Any]], calibration: float = 1.0) -> list[dict[str, Any]]:
    """Add revenue, score, reason, and rank, then sort best first."""
    by_keyword = {row["keyword"] for row in rows if row["verdict"] != "SKIP"}
    scored: list[dict[str, Any]] = []
    for row in rows:
        row = dict(row)
        volume = row["_volume"]
        row["volume_low"], row["volume_likely"], row["volume_high"] = volume or (None, None, None)
        row["score"] = 0.0
        if volume and row["difficulty"] is not None and row["verdict"] != "SKIP":
            row.update(
                estimate_revenue(
                    volume=volume,
                    difficulty=row["difficulty"],
                    topic=row["topic"],
                    cpc_usd=row["cpc_usd"],
                    click_factor=row["_click_factor"],
                    calibration=calibration,
                    measured_share=row["_measured_share"],
                )
            )
            row["score"] = opportunity_score(row["revenue_likely"], row["trend"])
        if not row["reason"]:
            weak = len(row["weak_tool_sites"])
            row["reason"] = (
                f"{volume[0]:,}-{volume[2]:,} searches/mo, difficulty {row['difficulty']:.0f}/100, "
                f"{weak} small tool site{'' if weak == 1 else 's'} already on page one"
            )
        reverse = _reverse_conversion(row["keyword"])
        row["companions"] = [reverse] if reverse in by_keyword else []
        scored.append(row)
    scored.sort(key=lambda r: (VERDICT_ORDER[r["verdict"]], -r["score"], r["keyword"]))
    for index, row in enumerate(scored, start=1):
        row["rank"] = index
    return scored


def _write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write the CSV; if Excel has it open, write beside it instead of failing."""
    flat = [
        {k: " | ".join(map(str, v)) if isinstance(v, list) else v for k, v in row.items()} for row in rows
    ]
    frame = pd.DataFrame(flat).reindex(columns=CSV_COLUMNS)
    for column in ("volume_low", "volume_likely", "volume_high", "clicks_low", "clicks_likely", "clicks_high"):
        frame[column] = frame[column].astype("Int64")
    text = frame.to_csv(index=False, lineterminator="\n")
    try:
        atomic_write_text(path, text)
        return path
    except PermissionError:
        alternative = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}.csv")
        atomic_write_text(alternative, text)
        print(f"[Rank] {path.name} is open in another program; wrote {alternative.name} instead.", flush=True)
        return alternative


def unchecked_medical(workspace: config.Workspace, industry: str = "all") -> list[dict[str, Any]]:
    """Medical tool keywords with enough volume that the audit leaves out, biggest first. Free: no requests."""
    candidates = select_audit_candidates(workspace)
    labels = triage_keywords({c["keyword"]: c["industry"] for c in candidates}, gemini_api_key="")
    found = [
        {"keyword": c["keyword"], "volume_low": c["_volume_low"]}
        for c in candidates
        if labels[c["keyword"]]["is_medical"]
        and labels[c["keyword"]]["is_tool_query"]
        and industry in {"all", labels[c["keyword"]]["topic"], c["industry"]}
    ]
    return sorted(found, key=lambda c: (-c["volume_low"], c["keyword"]))


def run_rank(
    workspace: config.Workspace,
    *,
    industry: str = "all",
    fx_override: float | None = None,
    ranks: DomainRanks | None = None,
    labels: dict[str, dict[str, Any]] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Rank everything audited so far and write the CSV and report together.

    The CSV and `rows` always hold every topic. `industry` narrows the report, `in_scope`, and `verdicts`.
    `write=False` only computes, for steps that need the ranking as input.
    """
    audited = load_audited(workspace)
    if not audited:
        return {"total": 0, "verdicts": {}, "csv": None, "report": None, "rows": [], "in_scope": []}
    if ranks is None:
        ranks = load_domain_ranks(
            str(r.get("domain") or "") for item in audited for r in item.get("organic_results") or []
        )
    if labels is None:
        labels = triage_keywords(
            {normalize_gkp_keyword(i["keyword"]): str(i.get("industry") or "general") for i in audited}
        )
    rows, calibration = build_rows(workspace, ranks=ranks, labels=labels, fx_override=fx_override)
    rows = score_rows(rows, calibration)
    in_scope = [r for r in rows if industry == "all" or industry in {r["topic"], r["industry"]}]
    csv_path = None
    if write:
        csv_path = _write_csv(rows, workspace.csv)
        report = render_report(
            in_scope,
            workspace=workspace,
            calibration=calibration,
            unchecked_medical=unchecked_medical(workspace, industry),
        )
        atomic_write_text(workspace.report, report)
    verdicts = {v: sum(r["verdict"] == v for r in in_scope) for v in VERDICT_ORDER}
    return {
        "total": len(rows),
        "verdicts": verdicts,
        "calibration": calibration,
        "csv": str(csv_path) if csv_path else None,
        "report": str(workspace.report) if write else None,
        "rows": rows,
        "in_scope": in_scope,
    }
