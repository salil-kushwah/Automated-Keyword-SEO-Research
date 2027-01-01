"""Difficulty, revenue, and trend maths. Pure functions; every constant lives in config.py."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from typing import Any

import config
from utils.domain_rank import DomainRanks


def is_tool_category(category: str) -> bool:
    return category in {"big_site_tool", "small_site_tool"}


def compute_difficulty(results: list[dict[str, Any]], ranks: DomainRanks) -> dict[str, Any]:
    """Score how hard the first page is to enter, from `{position, domain, category}` rows.

    Authority: how popular the ranking sites are, discounted when their page is not a tool.
    Saturation: how much of the page is already taken by tools.
    """
    rows = sorted(results, key=lambda r: int(r.get("position") or 99))[: len(config.POSITION_WEIGHTS)]
    if not rows:
        return {
            "difficulty": None,
            "authority": None,
            "saturation": None,
            "tools_in_top10": 0,
            "weak_tool_sites": [],
            "forums_in_top10": 0,
        }
    total = authority = saturation = 0.0
    weak_tools: list[str] = []
    for index, row in enumerate(rows):
        weight = config.POSITION_WEIGHTS[index]
        category = str(row.get("category") or "other")
        domain = str(row.get("domain") or "")
        total += weight
        authority += weight * ranks.strength(domain) * config.CATEGORY_FIT.get(category, 0.4)
        if is_tool_category(category):
            saturation += weight * 100.0
            if ranks.is_weak(domain) and domain not in weak_tools:
                weak_tools.append(domain)
    authority /= total
    saturation /= total
    return {
        "difficulty": round(
            config.AUTHORITY_WEIGHT * authority + config.SATURATION_WEIGHT * saturation, 1
        ),
        "authority": round(authority, 1),
        "saturation": round(saturation, 1),
        "tools_in_top10": sum(is_tool_category(str(r.get("category"))) for r in rows),
        "weak_tool_sites": weak_tools,
        "forums_in_top10": sum(r.get("category") == "forum" for r in rows),
    }


def likely_click_share(difficulty: float) -> float:
    """Interpolate the assumed click share for a difficulty."""
    curve = config.CLICK_SHARE_CURVE
    value = max(curve[0][0], min(curve[-1][0], difficulty))
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if value <= x1:
            return y0 + (y1 - y0) * (value - x0) / (x1 - x0)
    return curve[-1][1]


def cpc_rpm_factor(cpc_usd: float | None) -> float:
    """Advertisers paying more per click usually lifts display rates too; unknown CPC is neutral."""
    if cpc_usd is None:
        return 1.0
    for minimum, factor in config.CPC_RPM_FACTORS:
        if cpc_usd >= minimum:
            return factor
    return 1.0


def estimate_revenue(
    *,
    volume: tuple[int, int, int],
    difficulty: float,
    topic: str | None,
    cpc_usd: float | None = None,
    click_factor: float = 1.0,
    calibration: float = 1.0,
    measured_share: float | None = None,
) -> dict[str, float]:
    """Estimate monthly clicks and ad revenue as low/likely/high from `(low, likely, high)` volume."""
    likely = likely_click_share(difficulty) * calibration
    shares = (
        likely * config.CLICK_SHARE_LOW_FACTOR,
        likely,
        likely * config.CLICK_SHARE_HIGH_FACTOR,
    )
    if measured_share is not None:
        shares = (measured_share,) * 3
    else:
        shares = tuple(min(config.CLICK_SHARE_MAX, s) * click_factor for s in shares)
    rpms = [r * cpc_rpm_factor(cpc_usd) for r in config.get_topic_rpm(topic)]
    clicks = [v * s for v, s in zip(volume, shares)]
    revenue = [c * r / 1000.0 for c, r in zip(clicks, rpms)]
    return {
        "clicks_low": round(clicks[0]),
        "clicks_likely": round(clicks[1]),
        "clicks_high": round(clicks[2]),
        "revenue_low": round(revenue[0], 2),
        "revenue_likely": round(revenue[1], 2),
        "revenue_high": round(revenue[2], 2),
    }


def build_pass_odds(rows: list[dict[str, Any]]) -> Callable[[str, int], float]:
    """Learn from ranked keywords how often a topic and a search volume turn out winnable (BUILD)."""
    wins: Counter[tuple[str, Any]] = Counter()
    seen: Counter[tuple[str, Any]] = Counter()
    for row in rows:
        if row["verdict"] in {"BUILD", "TOO_HARD"} and row["volume_low"]:
            for key in (("all", 0), ("topic", row["topic"]), ("size", len(str(int(row["volume_low"]))))):
                seen[key] += 1
                wins[key] += row["verdict"] == "BUILD"
    prior = config.AUDIT_ODDS_PRIOR
    average = (wins["all", 0] + 1) / (seen["all", 0] + 2)

    def _rate(key: tuple[str, Any]) -> float:
        return (wins[key] + prior * average) / (seen[key] + prior)

    def odds(topic: str, volume_low: int) -> float:
        return _rate(("topic", topic)) * _rate(("size", len(str(int(volume_low))))) / average

    return odds


def opportunity_score(revenue_likely: float, trend: str) -> float:
    """Map likely monthly revenue, adjusted for trend, to 0-100 on a log scale."""
    adjusted = max(0.0, revenue_likely) * config.TREND_FACTORS.get(trend, 1.0)
    score = 100.0 * math.log1p(adjusted) / math.log1p(config.SCORE_100_REVENUE_USD)
    return round(min(100.0, score), 1)


def combine_trend(search_trend: str, yoy_change_pct: float | None, *, is_bucketed: bool = False) -> str:
    """Merge Google Trends direction with Keyword Planner's year-on-year change.

    Free accounts only report bucket moves: 0% means "same bucket", and -90% means "one bucket lower",
    which can be a drop from 10,100 to 9,900. So a bucket move is a hint, and Trends overrides it.
    """
    if yoy_change_pct is None or abs(yoy_change_pct) < 20:
        return search_trend
    planner = "growing" if yoy_change_pct > 0 else "declining"
    if is_bucketed:
        return f"maybe {planner}" if search_trend == "unknown" else search_trend
    if search_trend in {"unknown", planner}:
        return planner
    return "conflicting"
