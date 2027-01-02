"""Harvest, triage, SERP audit, sitemaps, Trends, Search Console, and the CLI."""

from __future__ import annotations

import gzip
import zipfile
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import config
import main as cli
from pipeline.feedback import compute_calibration, import_gsc, load_gsc, measured_click_share
from pipeline.harvest import run_harvest
from pipeline.rank import run_rank
from pipeline.serp_audit import (
    SerpAIClassification,
    align_classifications,
    find_dominant_domain,
    get_cached_serp,
    run_serp_audit,
    select_audit_candidates,
)
from pipeline.sitemaps import run_sitemap_miner, slug_url_to_keyword
from pipeline.trends import analyze_series, parse_trends_csv, run_trends
from pipeline.triage import KeywordTriage, TriageBatch, triage_keywords
from pipeline.volume import load_audited
from tests.conftest import audited_row, gemini_client
from utils.cache import DiskCache
from utils.storage import atomic_write_json, load_json


def _xml(*suggestions: str) -> SimpleNamespace:
    items = "".join(f'<CompleteSuggestion><suggestion data="{s}"/></CompleteSuggestion>' for s in suggestions)
    return SimpleNamespace(text=f"<toplevel>{items}</toplevel>", raise_for_status=lambda: None)


def _session(handler) -> SimpleNamespace:
    calls: list = []

    def call(url, **kwargs):
        calls.append(kwargs.get("json", kwargs.get("params", url)))
        result = handler(len(calls), url, kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    return SimpleNamespace(get=call, post=call, calls=calls)


# --- Harvest -----------------------------------------------------------------


def _harvest(path: Path, session, seeds=("jwt",), modifiers=("generator", "checker")) -> dict:
    return run_harvest(path, seeds=list(seeds), modifiers=list(modifiers), session=session, delay_sec=0)


def test_harvest_survives_a_failed_query_and_caches_the_rest(tmp_path: Path) -> None:
    session = _session(lambda n, *_: requests.Timeout("slow") if n == 1 else _xml("jwt checker", "jwt login"))
    res = _harvest(tmp_path / "raw.json", session)
    assert res["failed_queries"] == ["jwt generator"]
    assert [k["keyword"] for k in res["keywords"]] == ["jwt checker"]

    # The failure was not cached, so a re-run asks again; the success was, so it does not.
    retry = _session(lambda *_: _xml("jwt generator"))
    res = _harvest(tmp_path / "raw.json", retry)
    assert len(retry.calls) == 1
    assert {k["keyword"] for k in res["keywords"]} == {"jwt checker", "jwt generator"}


def test_block_page_is_an_error_not_an_empty_result(tmp_path: Path) -> None:
    page = SimpleNamespace(text="<html><body>unusual traffic<br/></body></html>", raise_for_status=lambda: None)
    session = _session(lambda *_: page)
    res = _harvest(tmp_path / "raw.json", session, modifiers=[f"m{i}" for i in range(20)])
    assert res["partial"] is True
    assert len(session.calls) == config.AUTOCOMPLETE_MAX_CONSECUTIVE_FAILURES
    assert res["empty_seeds"][0]["reason"] == "request_failed"
    assert not (config.CACHE_DIR / "autocomplete").exists()


def test_harvest_never_forgets_earlier_keywords(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    _harvest(path, _session(lambda *_: _xml("jwt checker")))
    _harvest(path, _session(lambda *_: _xml("dns checker")), seeds=["dns"])
    assert {k["keyword"] for k in load_json(path, {})["keywords"]} == {"jwt checker", "dns checker"}


# --- Triage ------------------------------------------------------------------


def _label(keyword: str, **overrides) -> KeywordTriage:
    base = {"topic": "dev_ai", "is_tool_query": True, "needs_server": False, "is_medical": False, "brand": ""}
    return KeywordTriage(keyword=keyword, **{**base, **overrides})


def test_triage_uses_gemini_then_cache_and_rules_add_warnings() -> None:
    batch = TriageBatch(
        items=[_label("psa calculator", topic="health"), _label("url redirect checker"), _label("invented")]
    )
    client = gemini_client(batch)
    wanted = {"psa calculator": "audio_video", "url redirect checker": "infra_dns", "forgotten tool test": "dev_ai"}
    args = {"gemini_api_key": "k", "client_factory": lambda _k: client, "batch_delay_sec": 0}
    labels = triage_keywords(wanted, **args)
    assert set(labels) == set(wanted)
    assert labels["psa calculator"]["topic"] == "health" and labels["psa calculator"]["is_medical"]
    assert labels["url redirect checker"]["needs_server"] is True
    assert labels["forgotten tool test"]["triage_source"] == "rules"
    triage_keywords({"psa calculator": "audio_video"}, **args)
    assert len(client.calls) == 1


def test_triage_never_blocks_the_run() -> None:
    client = gemini_client(ValueError("bad json"))
    labels = triage_keywords({"cps test": "gaming_hardware"}, gemini_api_key="k", client_factory=lambda _k: client)
    assert labels["cps test"]["topic"] == "gaming_hardware"


# --- SERP audit --------------------------------------------------------------


def _serper_response(*_args) -> SimpleNamespace:
    organic = [{"position": i, "title": "t", "link": f"https://s{i}.net/", "snippet": ""} for i in range(1, 6)]
    return SimpleNamespace(
        status_code=200, text="", json=lambda: {"organic": organic}, raise_for_status=lambda: None
    )


def _classification() -> SerpAIClassification:
    return SerpAIClassification(
        keyword="anything",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        result_classifications=[{"position": 1, "domain": "wrong.com", "category": "small_site_tool"}],
        weakness_reasons=[],
        execution_type="Client-Side",
    )


def _ready(workspace: config.Workspace, volumes: dict[str, int], audited: list[dict] | None = None) -> None:
    rows = [{"keyword": k, "industry": "dev_ai", "schema_version": 2} for k in volumes]
    atomic_write_json(workspace.raw_keywords, {"keywords": rows})
    atomic_write_json(workspace.gkp, {"keywords": {k: {"monthly_searches": v} for k, v in volumes.items()}})
    atomic_write_json(workspace.audited, {"opportunities": audited or []})


def _audit(workspace, session, *responses, budget=10) -> dict:
    client = gemini_client(*responses)
    return run_serp_audit(
        workspace,
        budget=budget,
        serper_api_key="k",
        gemini_api_key="k",
        session=session,
        genai_client_factory=lambda _k: client,
        gemini_delay_sec=0,
    )


def test_candidates_need_volume_and_are_never_repeated(workspace: config.Workspace) -> None:
    volumes = {"a calculator": 5000, "b calculator": 500, "tiny calculator": 20, "c calculators": 9000}
    _ready(workspace, volumes, audited=[audited_row("c calculator")])
    assert [c["keyword"] for c in select_audit_candidates(workspace)] == ["a calculator", "b calculator"]


def test_synonyms_share_one_credit_and_giants_come_last(workspace: config.Workspace) -> None:
    _ready(workspace, {"dscr calculator": 1, "debt ratio calculator": 1, "spf checker": 1, "huge calculator": 1})
    bids = {"monthly_searches": 5000, "cpc_low": 33.47, "cpc_high": 464.79}
    atomic_write_json(
        workspace.gkp,
        {
            "keywords": {
                "dscr calculator": {"keyword": "dscr calculator", **bids},
                "debt ratio calculator": {"keyword": "debt ratio calculator", **bids},
                "spf check": {"keyword": "spf check", "monthly_searches": 300},
                "huge calculator": {"keyword": "huge calculator", "monthly_searches": 2_000_000},
            }
        },
    )
    found = [c["keyword"] for c in select_audit_candidates(workspace)]
    assert found[:2] == ["dscr calculator", "huge calculator"]
    assert len(found) == 3 and found[2] in {"spf check", "spf checker"}  # one credit, either spelling
    atomic_write_json(workspace.audited, {"opportunities": [audited_row("dscr calculator")]})
    assert "debt ratio calculator" not in [c["keyword"] for c in select_audit_candidates(workspace)]


def test_kinds_of_keyword_that_kept_failing_move_down(workspace: config.Workspace) -> None:
    _ready(workspace, {"a calculator": 50_000, "b calculator": 5000})
    assert [c["keyword"] for c in select_audit_candidates(workspace)] == ["a calculator", "b calculator"]
    past = [{"verdict": "TOO_HARD", "topic": "x", "volume_low": 10_000}] * 200
    past += [{"verdict": "BUILD", "topic": "y", "volume_low": 1000}] * 200
    assert [c["keyword"] for c in select_audit_candidates(workspace, past=past)] == ["b calculator", "a calculator"]


def test_longer_versions_of_a_keyword_wait(workspace: config.Workspace) -> None:
    _ready(workspace, {"fence calculator": 5000, "fence calculator wood": 4000, "b calculator": 500})
    session = _session(_serper_response)
    _audit(workspace, session, TriageBatch(items=[]), _classification(), budget=2)
    assert [c["q"] for c in session.calls] == ["fence calculator", "b calculator"]


def test_audit_respects_budget_then_continues_where_it_stopped(workspace: config.Workspace) -> None:
    _ready(workspace, {"a calculator": 5000, "b calculator": 500, "c calculator": 300})
    session = _session(_serper_response)
    triage = TriageBatch(items=[])
    first = _audit(workspace, session, triage, _classification(), budget=2)
    assert (first["audited_this_run"], first["serper_calls"]) == (2, 2)
    second = _audit(workspace, session, triage, _classification(), budget=2)
    assert second["audited_this_run"] == 1
    assert [c["q"] for c in session.calls] == ["a calculator", "b calculator", "c calculator"]
    saved = load_audited(workspace)
    assert len(saved) == 3
    assert saved[0]["audit"]["result_classifications"][0]["domain"] == "s1.net"  # real result wins
    assert saved[0]["audit"]["result_classifications"][1]["category"] == "other"


def test_triage_rejects_before_spending_credits(workspace: config.Workspace) -> None:
    _ready(workspace, {"fancy template": 5000, "psa calculator": 5000})
    session = _session(_serper_response)
    triage = TriageBatch(items=[_label("fancy template", is_tool_query=False), _label("psa calculator")])
    res = _audit(workspace, session, triage)
    assert sorted(res["rejected_by_triage"]) == ["fancy template", "psa calculator"]
    assert session.calls == []


def test_one_bad_gemini_reply_does_not_stop_the_run(workspace: config.Workspace) -> None:
    _ready(workspace, {"a calculator": 5000, "b calculator": 500})
    res = _audit(
        workspace, _session(_serper_response), TriageBatch(items=[]), ValueError("malformed"), _classification()
    )
    assert [f["keyword"] for f in res["failed"]] == ["a calculator"]
    assert [r["keyword"] for r in load_audited(workspace)] == ["b calculator"]


def test_repeated_service_failures_stop_instead_of_burning_credits(workspace: config.Workspace) -> None:
    _ready(workspace, {f"{c} calculator": 5000 for c in "abcdefgh"})
    session = _session(_serper_response)
    res = _audit(workspace, session, TriageBatch(items=[]), Exception("500 INTERNAL"))
    assert len(session.calls) == config.AUDIT_MAX_CONSECUTIVE_FAILURES
    assert "500 INTERNAL" in res["stopped_reason"]


def test_temporary_serper_errors_are_retried_and_credit_errors_stop(workspace: config.Workspace) -> None:
    _ready(workspace, {"a calculator": 5000, "b calculator": 500})

    def flaky(n, *_):
        if n == 1:
            return SimpleNamespace(status_code=503, text="", raise_for_status=lambda: None)
        if n == 2:
            return _serper_response()
        return SimpleNamespace(status_code=400, text="Not enough credits")

    res = _audit(workspace, _session(flaky), TriageBatch(items=[]), _classification())
    assert res["audited_this_run"] == 1
    assert "Not enough credits" in res["stopped_reason"]
    assert len(load_audited(workspace)) == 1


def test_gemini_quota_keeps_progress(workspace: config.Workspace) -> None:
    _ready(workspace, {"a calculator": 5000, "b calculator": 500})
    quota = RuntimeError("GenerateRequestsPerDay")
    res = _audit(workspace, _session(_serper_response), TriageBatch(items=[]), _classification(), quota)
    assert "Gemini daily quota" in res["stopped_reason"]
    assert len(load_audited(workspace)) == 1


def test_old_five_result_serps_are_reused_but_not_across_countries(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path, "serper")
    cache.set({"q": "x", "gl": "us", "num": 5}, {"organic": []})
    assert get_cached_serp("x", cache, gl="us") == {"organic": []}
    assert get_cached_serp("x", cache, gl="ca") is None


def test_dominant_domain_and_alignment() -> None:
    results = [{"position": i, "domain": d} for i, d in enumerate(["a.acme.com", "acme.com", "b.acme.com", "x.net"], 1)]
    assert find_dominant_domain(results) == "acme.com"
    assert find_dominant_domain(results[2:]) is None
    assert [c["category"] for c in align_classifications(results[:2], [{"position": 2, "category": "forum"}])] == [
        "other",
        "forum",
    ]


# --- Sitemaps ----------------------------------------------------------------


def test_slugs_must_name_a_tool() -> None:
    assert slug_url_to_keyword("https://a.net/tools/hay-bale-calculator.html") == "hay bale calculator"
    for path in ("south-euclid", "get-a-quote", "blog/fee-calculator", "sitemap-rss.xml", "invoice-generator.png", "fee-calculator-2019"):
        assert slug_url_to_keyword(f"https://a.net/{path}") is None


def test_sitemaps_skip_big_sites_read_gzip_and_move_on(workspace, ranks) -> None:
    row = audited_row("hay calculator", ["giant.com", "small.net"])
    atomic_write_json(workspace.audited, {"opportunities": [row]})
    index = "<sitemapindex><sitemap><loc>https://small.net/posts.xml</loc></sitemap><sitemap>" \
            "<loc>https://small.net/tools.xml.gz</loc></sitemap></sitemapindex>"
    tools = gzip.compress(b"<urlset><url><loc>https://small.net/bale-weight-calculator</loc></url></urlset>")

    def respond(_n, url, _kwargs):
        body = {"https://small.net/sitemap.xml": index.encode(), "https://small.net/tools.xml.gz": tools}.get(url)
        return SimpleNamespace(
            status_code=200 if body else 404, content=body or b"", text=(body or b"").decode("latin-1")
        )

    session = _session(respond)
    res = run_sitemap_miner(workspace, ranks=ranks, session=session, delay_sec=0)
    assert (res["domains_checked"], res["new_keywords"]) == (1, 1)
    assert not any("giant.com" in str(c) for c in session.calls)
    again = run_sitemap_miner(workspace, ranks=ranks, session=session, delay_sec=0)
    assert (again["domains_checked"], again["total_keywords"]) == (0, 1)


# --- Trends ------------------------------------------------------------------


def _weekly(values: list[float]) -> list[tuple[str, float]]:
    start = date(2022, 1, 2)
    return [((start + timedelta(weeks=i)).isoformat(), v) for i, v in enumerate(values)]


def test_trend_direction_and_season() -> None:
    assert analyze_series(_weekly([10] * 52 + [20] * 52))["trend"] == "growing"
    assert analyze_series(_weekly([20] * 52 + [10] * 52))["trend"] == "declining"
    assert analyze_series(_weekly([20] * 104))["trend"] == "stable"
    assert analyze_series(_weekly([0] * 90 + [50] * 14))["trend"] == "unknown"
    assert analyze_series(_weekly([20] * 50))["trend"] == "unknown"
    seasonal = [(d, 90.0 if d[5:7] == "04" else 20.0) for d, _ in _weekly([0] * 156)]
    assert analyze_series(seasonal)["peak_months"] == [4]


def test_trends_outage_saves_progress_and_never_raises(workspace: config.Workspace) -> None:
    def fetch(keyword: str, _geo: str, _hl: str):
        if keyword == "b tool":
            raise RuntimeError("The request failed: code 429")
        return _weekly([10] * 52 + [20] * 52)

    res = run_trends(workspace, ["a tool", "b tool", "c tool"], fetch=fetch)
    assert res["updated"] == 1 and "--trends-csv" in res["stopped_reason"]
    assert load_json(workspace.trends, {})["keywords"]["a tool"]["trend"] == "growing"
    assert run_trends(workspace, ["a tool"], fetch=fetch)["updated"] == 0


def test_trends_csv(tmp_path: Path) -> None:
    path = tmp_path / "multiTimeline.csv"
    path.write_text("Category: All\n\nWeek,CPS Test: (United States)\n2026-01-04,<1\n2026-01-11,40\n", "utf-8")
    assert parse_trends_csv(path) == {"cps test": [("2026-01-04", 0.5), ("2026-01-11", 40.0)]}


# --- Search Console ----------------------------------------------------------


def test_search_console_zip(tmp_path: Path, workspace: config.Workspace) -> None:
    path = tmp_path / "export.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Queries.csv", "Top queries,Clicks,Impressions,CTR,Position\nCPS Test,12,\"1,200\",1%,8.4\n")
    assert import_gsc(path, workspace) == {"queries": 1}
    row = load_gsc(workspace)["cps test"]
    assert row == {"clicks": 12.0, "impressions": 1200.0, "position": 8.4}
    assert measured_click_share(row) == pytest.approx(0.01)
    assert measured_click_share({"clicks": 1, "impressions": 3, "position": 1}) is None


def test_calibration_needs_enough_keywords_and_is_bounded() -> None:
    assert compute_calibration([(0.1, 0.05)] * 3) == 1.0
    assert compute_calibration([(0.1, 0.05)] * 10) == 2.0
    assert compute_calibration([(0.0, 0.05)] * 10) == config.GSC_CALIBRATION_BOUNDS[0]


# --- CLI ---------------------------------------------------------------------


def test_dry_run_changes_nothing(tmp_path: Path, capsys) -> None:
    assert cli.main(["--dry-run", "--country", "ca", "--language", "fr"]) == 0
    assert "market ca/fr" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_cli_imports_then_exports_batches(tmp_path: Path, workspace, capsys) -> None:
    _ready(workspace, {})
    rows = [{"keyword": k, "industry": "dev_ai", "schema_version": 2} for k in ("a calculator", "b calculator")]
    atomic_write_json(workspace.raw_keywords, {"keywords": rows})
    export = tmp_path / "Keyword Stats 1.csv"
    export.write_text("Keyword,Avg. monthly searches\na calculator,900\n", encoding="utf-8")
    assert cli.main(["--step", "volume", "--gkp", str(export)]) == 0
    assert (workspace.gkp_batches / "batch_01.txt").read_text(encoding="utf-8") == "b calculator\n"
    assert "1 keywords need volume" in capsys.readouterr().out


def test_cli_reports_errors_cleanly(capsys) -> None:
    assert cli.main(["--step", "volume", "--gkp", "missing.csv"]) == 1
    assert "not found" in capsys.readouterr().err


def test_a_too_hard_variant_lends_no_volume() -> None:
    from pipeline.rank import group_rows

    def row(keyword: str, verdict: str, volume: tuple[int, int, int]) -> dict:
        return {"keyword": keyword, "verdict": verdict, "_volume": volume, "_urls": {"a", "b", "c"}}

    easy = row("anagram generator", "BUILD", (10, 30, 100))
    hard = row("anagram solver", "TOO_HARD", (1000, 3000, 10_000))
    also_easy = row("anagram maker", "BUILD", (10, 30, 100))
    (grouped,) = group_rows([easy, hard, also_easy])
    assert grouped["variants"] == ["anagram solver", "anagram maker"]
    assert grouped["_volume"] == (10, 30, 200)


def test_known_label_mistakes_are_corrected(monkeypatch) -> None:
    monkeypatch.setattr(config, "KEYWORD_CORRECTIONS", {"deck checker": {"topic": "game_helpers"}})
    assert triage_keywords({"deck checker": "trades_diy"}, gemini_api_key="")["deck checker"]["topic"] == "game_helpers"


def test_a_medical_keyword_never_joins_a_build_page() -> None:
    from pipeline.rank import group_rows

    def row(keyword: str, verdict: str, volume: tuple[int, int, int]) -> dict:
        return {"keyword": keyword, "verdict": verdict, "_volume": volume, "_urls": {"a", "b", "c"}}

    build = row("ratio calculator", "BUILD", (10, 30, 100))
    medical = row("dose ratio calculator", "REVIEW", (1000, 3000, 10_000))
    also_medical = row("dosage ratio calculator", "REVIEW", (10, 30, 100))
    first, second = group_rows([build, medical, also_medical])
    assert (first["variants"], first["_volume"]) == ([], (10, 30, 100))
    assert (second["verdict"], second["variants"]) == ("REVIEW", ["dosage ratio calculator"])


def _medical_and_dev(workspace: config.Workspace) -> None:
    """One audited medical keyword, one audited developer keyword, one medical keyword never audited."""
    health = {**audited_row("bmi calculator"), "industry": "science_stats"}
    _ready(workspace, {"bmi calculator": 5000, "json viewer": 5000, "dosage calculator": 900}, [health, audited_row("json viewer")])
    row = {"keyword": "dosage calculator", "industry": "science_stats", "schema_version": 2}
    atomic_write_json(workspace.raw_keywords, {"keywords": [row]})


def test_report_without_build_still_shows_what_needs_judgement(workspace, ranks) -> None:
    _medical_and_dev(workspace)
    res = run_rank(workspace, industry="science_stats", ranks=ranks)
    report = workspace.report.read_text(encoding="utf-8")
    assert "No keyword currently qualifies as BUILD" in report
    assert "Needs your judgement" in report and "**bmi calculator**" in report
    assert "- dosage calculator (900+ searches/mo)" in report
    assert [r["keyword"] for r in res["in_scope"]] == ["bmi calculator"]
    assert res["verdicts"]["BUILD"] == 0 and len(res["rows"]) == 2  # the CSV keeps every topic


def test_industry_narrows_the_screen_and_the_report_survives_later_steps(workspace, ranks, monkeypatch, capsys) -> None:
    _medical_and_dev(workspace)
    monkeypatch.setattr("pipeline.rank.load_domain_ranks", lambda _domains: ranks)
    assert cli.main(["--step", "rank", "--industry", "science_stats"]) == 0
    out = capsys.readouterr().out
    assert "REVIEW 1" in out and "json viewer" not in out
    before = workspace.report.read_text(encoding="utf-8")
    assert cli.main(["--step", "volume", "--industry", "science_stats"]) == 0
    assert workspace.report.read_text(encoding="utf-8") == before


def test_next_command_keeps_market_and_topic(capsys) -> None:
    res = {"missing_count": 1, "dropped_as_not_tools": 0, "files": ["batch_01.txt"]}
    args = cli.parse_args(["--country", "ca", "--language", "fr", "--industry", "dev_ai"])
    cli._print_batches(res, cli._same_scope_flags(args))
    assert "main.py --country ca --language fr --industry dev_ai --gkp" in capsys.readouterr().out
    assert cli._same_scope_flags(cli.parse_args([])) == ""


@pytest.mark.parametrize("flags", [["--country", "usa"], ["--country", "../x"], ["--language", "../x"]])
def test_bad_market_codes_are_refused(flags: list[str], tmp_path: Path, capsys) -> None:
    assert cli.main(["--dry-run", *flags]) == 1
    assert "code" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def _mine(workspace: config.Workspace, ranks, pages: dict[str, str | int]) -> dict:
    """Run the miner against fake pages: text means 200, a number is that status, missing means 404."""

    def respond(_n, url, _kwargs):
        page = pages.get(url, 404)
        text = page if isinstance(page, str) else ""
        return SimpleNamespace(status_code=200 if text else page, content=text.encode(), text=text)

    return run_sitemap_miner(workspace, ranks=ranks, session=_session(respond), delay_sec=0)


def _urlset(*urls: str) -> str:
    return "<urlset>" + "".join(f"<url><loc>{u}</loc></url>" for u in urls) + "</urlset>"


@pytest.mark.parametrize("status", [429, 503])
def test_a_site_that_is_down_is_tried_again_but_not_forever(workspace, ranks, status: int) -> None:
    atomic_write_json(workspace.audited, {"opportunities": [audited_row("hay calculator", ["small.net"])]})
    down = {"https://small.net/sitemap.xml": status, "https://small.net/robots.txt": status}
    assert _mine(workspace, ranks, down)["domains_checked"] == 1
    up = {"https://small.net/sitemap.xml": _urlset("https://small.net/bale-weight-calculator")}
    assert _mine(workspace, ranks, up)["new_keywords"] == 1
    assert _mine(workspace, ranks, up)["domains_checked"] == 0

    atomic_write_json(workspace.sitemap_keywords, {})
    for _ in range(config.SITEMAP_MAX_ATTEMPTS):
        _clear_sitemap_cache()
        assert _mine(workspace, ranks, down)["domains_checked"] == 1
    assert _mine(workspace, ranks, down)["domains_checked"] == 0


def _clear_sitemap_cache() -> None:
    for file in (config.CACHE_DIR / "sitemaps").glob("*.json"):
        file.unlink()


def test_every_sitemap_in_robots_is_tried(workspace, ranks) -> None:
    atomic_write_json(workspace.audited, {"opportunities": [audited_row("hay calculator", ["small.net"])]})
    pages = {
        "https://small.net/robots.txt": "Sitemap: https://small.net/dead.xml\nSitemap: https://small.net/live.xml",
        "https://small.net/live.xml": _urlset("https://small.net/bale-weight-calculator"),
    }
    assert _mine(workspace, ranks, pages)["new_keywords"] == 1


def test_a_second_site_does_not_recount_or_take_over_a_keyword(workspace, ranks) -> None:
    for domain, new in (("first.net", 1), ("second.net", 0)):
        atomic_write_json(workspace.audited, {"opportunities": [audited_row("hay calculator", [domain])]})
        pages = {f"https://{domain}/sitemap.xml": _urlset(f"https://{domain}/bale-weight-calculator")}
        assert _mine(workspace, ranks, pages)["new_keywords"] == new
    (stored,) = load_json(workspace.sitemap_keywords, {})["keywords"]
    assert stored["source_domain"] == "first.net"
