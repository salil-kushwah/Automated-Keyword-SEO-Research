"""Difficulty, revenue, verdicts, grouping, and the written outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import config
import pipeline.rank as rank_mod
from pipeline.rank import decide_verdict, run_rank
from pipeline.triage import heuristic_triage
from tests.conftest import audited_row, serp
from utils.domain_rank import DomainRanks
from pipeline.serp_audit import correct_page_types
from utils.scoring import combine_trend, compute_difficulty, estimate_revenue, likely_click_share, opportunity_score
from utils.storage import atomic_write_json


def _difficulty(domains: list[str], categories: list[str], ranks: DomainRanks) -> dict:
    return compute_difficulty(serp(domains, categories)[1], ranks)


def test_difficulty_separates_strong_sites_from_hobby_sites(ranks: DomainRanks) -> None:
    tools = ["small_site_tool"] * 10
    hobby = _difficulty([f"hobby{i}.net" for i in range(10)], tools, ranks)
    giants = _difficulty(["giant.com"] * 10, tools, ranks)
    forums = _difficulty(["giant.com"] * 10, ["forum"] * 10, ranks)
    assert hobby["difficulty"] < config.MAX_BUILD_DIFFICULTY < giants["difficulty"]
    assert forums["difficulty"] < giants["difficulty"]  # a forum answer leaves room for a tool
    assert len(hobby["weak_tool_sites"]) == 10 and giants["weak_tool_sites"] == []
    assert compute_difficulty([], ranks)["difficulty"] is None


def test_top_positions_matter_most(ranks: DomainRanks) -> None:
    tools = ["small_site_tool"] * 5
    strong_first = _difficulty(["giant.com", "a.net", "b.net", "c.net", "d.net"], tools, ranks)
    strong_last = _difficulty(["a.net", "b.net", "c.net", "d.net", "giant.com"], tools, ranks)
    assert strong_first["difficulty"] > strong_last["difficulty"]


def test_revenue_follows_volume_difficulty_and_value() -> None:
    def likely(**overrides) -> float:
        args = {"volume": (1_000, 3_162, 10_000), "difficulty": 40.0, "topic": "dev_ai", **overrides}
        return estimate_revenue(**args)["revenue_likely"]

    base = likely()
    assert base == pytest.approx(3_162 * 0.05 * 3.0 / 1000, abs=0.01)
    assert likely(volume=(10_000, 31_623, 100_000)) > base > likely(difficulty=60.0)
    assert likely(topic="realestate_finance") > base and likely(cpc_usd=12.0) > base
    assert likely(click_factor=0.3) < base
    result = estimate_revenue(volume=(1_000, 3_162, 10_000), difficulty=40.0, topic="dev_ai")
    assert result["revenue_low"] < result["revenue_likely"] < result["revenue_high"]


def test_click_share_never_rises_with_difficulty() -> None:
    shares = [likely_click_share(d) for d in range(0, 101, 5)]
    assert shares == sorted(shares, reverse=True)


def test_score_range_and_trend_effect() -> None:
    assert opportunity_score(0.0, "stable") == 0.0
    assert opportunity_score(10_000.0, "stable") == 100.0
    assert opportunity_score(5.0, "growing") > opportunity_score(5.0, "stable") > opportunity_score(5.0, "declining")


@pytest.mark.parametrize(
    ("trends", "yoy", "expected"),
    [
        ("growing", -90.0, "conflicting"),
        ("unknown", -90.0, "declining"),
        ("declining", -90.0, "declining"),
        ("stable", 0.0, "stable"),
        ("unknown", 900.0, "growing"),
        ("growing", None, "growing"),
    ],
)
def test_planner_change_corrects_trends(trends: str, yoy: float | None, expected: str) -> None:
    assert combine_trend(trends, yoy) == expected


@pytest.mark.parametrize(
    ("overrides", "verdict"),
    [
        ({}, "BUILD"),
        ({"volume": None}, "NEEDS_VOLUME"),
        ({"volume": (10, 32, 100)}, "LOW_DEMAND"),
        ({"difficulty": 80.0}, "TOO_HARD"),
        ({"medical": True}, "REVIEW"),
        ({"stale": True}, "SKIP"),
        ({"dominant_domain": "giant.com"}, "SKIP"),
        ({"is_tool_query": False}, "SKIP"),
        ({"audit": {"has_clear_tool_intent": False}}, "SKIP"),
    ],
)
def test_verdicts(overrides: dict, verdict: str) -> None:
    args = {
        "audit": {"has_clear_tool_intent": True},
        "dominant_domain": None,
        "stale": False,
        "medical": False,
        "volume": (1_000, 3_162, 10_000),
        "difficulty": 40.0,
    }
    assert decide_verdict(**{**args, **overrides})[0] == verdict


def _volume(low: int, high: int, **extra) -> dict:
    likely = int((low * high) ** 0.5)
    return {
        "monthly_searches": likely,
        "monthly_searches_min": low,
        "monthly_searches_max": high,
        "monthly_searches_is_range": True,
        "currency": "INR",
        **extra,
    }


def _rank(workspace: config.Workspace, ranks: DomainRanks, rows: list[dict], gkp: dict, **kwargs) -> dict:
    atomic_write_json(workspace.audited, {"opportunities": rows})
    atomic_write_json(workspace.gkp, {"keywords": gkp})
    labels = {r["keyword"]: heuristic_triage(r["keyword"], "dev_ai") for r in rows}
    return run_rank(workspace, ranks=ranks, labels=labels, **kwargs)


def test_rank_end_to_end(workspace: config.Workspace, ranks: DomainRanks) -> None:
    shared = ["x.net", "y.net", "z.net", "w.net"]
    rows = [
        audited_row("json viewer", shared),
        audited_row("json tree viewer", shared),
        audited_row("px to rem"),
        audited_row("rem to px"),
        audited_row("url redirect checker"),
        audited_row("psa calculator"),
        audited_row("hard calculator", ["giant.com"] * 2 + ["medium.org"] * 2),
        audited_row("unknown calculator"),
        {**audited_row("not a tool", shared, has_clear_tool_intent=False)},
    ]
    big, small = _volume(10_000, 100_000, cpc=1000.0), _volume(1_000, 10_000)
    gkp = {r["keyword"]: small for r in rows if r["keyword"] != "unknown calculator"} | {"json viewer": big}
    res = _rank(workspace, ranks, rows, gkp, fx_override=0.01)
    by = {r["keyword"]: r for r in res["rows"]}

    assert res["rows"][0]["keyword"] == "json viewer"
    assert by["json viewer"]["variants"] == ["json tree viewer"]
    assert by["json viewer"]["cpc_usd"] == 10.0  # rupees converted, not read as dollars
    assert by["json viewer"]["volume_high"] == 110_000 and by["json viewer"]["volume_low"] == 10_000
    assert by["not a tool"]["verdict"] == "SKIP"  # shares results but never joins a group
    assert by["px to rem"]["companions"] == ["rem to px"]
    assert by["url redirect checker"]["needs_server"] is True  # the AI label said Client-Side
    assert by["psa calculator"]["verdict"] == "REVIEW"
    assert by["hard calculator"]["verdict"] == "TOO_HARD"
    assert by["unknown calculator"]["verdict"] == "NEEDS_VOLUME"

    frame = pd.read_csv(res["csv"])
    assert list(frame["rank"]) == list(range(1, len(frame) + 1))
    assert set(frame["keyword"]) == set(by)
    report = Path(res["report"]).read_text(encoding="utf-8")
    assert "10,000-110,000" in report and "1 audited keywords still need" in report
    assert "psa calculator" in report.split("## Needs your judgement")[1]


def test_csv_open_in_excel_does_not_lose_the_run(workspace, ranks, monkeypatch) -> None:
    real = rank_mod.atomic_write_text

    def locked(path: Path, text: str) -> None:
        if path == workspace.csv:
            raise PermissionError("open in Excel")
        real(path, text)

    monkeypatch.setattr(rank_mod, "atomic_write_text", locked)
    res = _rank(workspace, ranks, [audited_row("json viewer")], {"json viewer": _volume(1_000, 10_000)})
    assert Path(res["csv"]).exists() and Path(res["csv"]) != workspace.csv
    assert workspace.report.exists()


def test_search_console_replaces_assumptions(workspace, ranks) -> None:
    rows, gkp = [audited_row("json viewer")], {"json viewer": _volume(1_000, 10_000)}
    assumed = _rank(workspace, ranks, rows, gkp)["rows"][0]["clicks_likely"]
    atomic_write_json(
        workspace.gsc, {"queries": {"json viewer": {"clicks": 1, "impressions": 1000, "position": 18.0}}}
    )
    row = run_rank(workspace, ranks=ranks, labels={"json viewer": heuristic_triage("json viewer")})["rows"][0]
    assert row["gsc_position"] == 18.0
    assert row["clicks_likely"] == 3 < assumed


def test_nothing_audited_writes_nothing(workspace, ranks) -> None:
    assert run_rank(workspace, ranks=ranks)["total"] == 0
    assert not workspace.csv.exists()


def test_bucket_moves_are_only_hints() -> None:
    assert combine_trend("unknown", -90.0, is_bucketed=True) == "maybe declining"
    assert combine_trend("stable", -90.0, is_bucketed=True) == "stable"
    assert combine_trend("unknown", -90.0) == "declining"


def test_calculators_labelled_as_articles_count_as_tools() -> None:
    titles = {
        "keepertax.com": "1099 Tax Calculator 2026: How Much Will I Owe?",
        "blog.com": "How to use a 1099 tax calculator",
        "news.com": "1099 taxes explained",
        "www.youtube.com": "1099 Tax Calculator",
    }
    organic = [{"position": i, "domain": d, "title": t} for i, (d, t) in enumerate(titles.items(), 1)]
    labels = [{"position": r["position"], "domain": r["domain"], "category": "article"} for r in organic]
    fixed = correct_page_types("1099 tax calculator", organic, labels)
    assert [r["category"] for r in fixed] == ["small_site_tool", "article", "article", "article"]
