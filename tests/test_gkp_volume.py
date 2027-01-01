"""Keyword Planner import, the keyword pool, and paste-ready batches."""

from __future__ import annotations

from pathlib import Path

import pytest

import config
import pipeline.volume as volume_mod
from pipeline.harvest import build_seed_queries
from pipeline.triage import heuristic_triage
from pipeline.volume import export_gkp_batches, keywords_needing_volume, load_keyword_pool, volume_range
from tests.conftest import audited_row
from utils.gkp import GkpLookup, import_gkp, load_gkp_metrics, parse_gkp_csv, same_searches_key
from utils.storage import atomic_write_json

HEADER = (
    "Keyword\tCurrency\tSegmentation\tAvg. monthly searches\tThree month change\tYoY change\tCompetition\t"
    "Competition (indexed value)\tTop of page bid (low range)\tTop of page bid (high range)\tSearches: Nov 2026"
)


def write_export(path: Path, *rows: str) -> Path:
    banner = ["Keyword Stats", "1 December 2022 - 30 November 2026"]
    path.write_text("\n".join([*banner, HEADER, "\t\tAll\t60550.0", *rows]), encoding="utf-16")
    return path


def test_free_account_buckets_become_ranges(tmp_path: Path) -> None:
    parsed = parse_gkp_csv(
        write_export(
            tmp_path / "x.csv",
            "base64 to pdf\tINR\t\t5000.0\t-90%\t-90%\tLow\t7\t10\t30\t",
            "exact tool\tUSD\t\t1200\t0%\t\u221e\tHigh\t90\t\t\t1100",
            "no data\tINR\t\t\t\t\t\t\t\t\t",
        )
    )
    assert set(parsed) == {"base64 to pdf", "exact tool", "no data"}
    row = parsed["base64 to pdf"]
    assert volume_range(row) == (1_000, 3_162, 10_000)
    assert row["yoy_change_pct"] == -90.0
    assert row["cpc"] == 20.0
    # Label and index are separate columns; they used to be picked at random.
    assert (row["gkp_competition"], row["gkp_competition_index"]) == ("Low", 7.0)
    assert volume_range(parsed["exact tool"]) == (1200, 1200, 1200)
    assert parsed["exact tool"]["yoy_change_pct"] is None
    assert volume_range(parsed["no data"]) is None


@pytest.mark.parametrize(
    ("text", "expected"), [("1K - 10K", (1000, 3162, 10000)), ("< 10", (0, 3, 10)), ("1,500", (1500,) * 3)]
)
def test_text_ranges(tmp_path: Path, text: str, expected: tuple[int, int, int]) -> None:
    path = tmp_path / "x.csv"
    path.write_text(f'Keyword,Avg. monthly searches\nsome tool,"{text}"\n', encoding="utf-8")
    assert volume_range(parse_gkp_csv(path)["some tool"]) == expected


def test_folder_import_prefers_newest_and_keeps_known_volume(tmp_path: Path) -> None:
    write_export(tmp_path / "Keyword Stats 2026-12-01.csv", "a tool\tUSD\t\t500.0", "b tool\tUSD\t\t500.0")
    write_export(tmp_path / "Keyword Stats 2026-12-31.csv", "a tool\tUSD\t\t5000.0", "b tool\tUSD\t\t")
    (tmp_path / "unrelated.csv").write_text("x,y", encoding="utf-8")
    out = tmp_path / "gkp.json"
    res = import_gkp(tmp_path, out)
    assert (len(res["files"]), res["new_count"]) == (2, 2)
    stored = load_gkp_metrics(out)
    assert stored["a tool"]["monthly_searches"] == 3162
    assert stored["b tool"]["monthly_searches"] == 316
    with pytest.raises(FileNotFoundError):
        import_gkp(tmp_path / "nope.csv", out)


def _seed_pool(workspace: config.Workspace) -> None:
    def rows(*names: str) -> dict:
        return {"keywords": [{"keyword": n, "industry": "dev_ai", "schema_version": 2} for n in names]}

    atomic_write_json(
        workspace.raw_keywords,
        rows("json tool calculator", "json tools calculator online free", "jwt login", "board foot", "what is jwt"),
    )
    atomic_write_json(workspace.sitemap_keywords, rows("south euclid", "harvest bale calculator"))
    good = {**audited_row("cps test"), "related_searches": ["right click cps test", "cps test reddit"]}
    brand = {**audited_row("acme app", is_navigational=True), "related_searches": ["acme calculator"]}
    atomic_write_json(workspace.audited, {"opportunities": [good, brand]})


def test_pool_merges_sources_and_removes_junk(workspace: config.Workspace) -> None:
    _seed_pool(workspace)
    pool = {row["keyword"]: row["source"] for row in load_keyword_pool(workspace)}
    assert pool == {
        "json tool calculator": "autocomplete",
        "json tools calculator online free": "autocomplete",
        "board foot": "autocomplete",
        "cps test": "audited",
        "acme app": "audited",
        "right click cps test": "related_search",
        "harvest bale calculator": "sitemap",
    }


def test_batches_skip_known_keywords_and_variants(workspace: config.Workspace, monkeypatch) -> None:
    _seed_pool(workspace)
    monkeypatch.setattr(config, "GKP_BATCH_SIZE", 2)
    atomic_write_json(workspace.gkp, {"keywords": {"cps test": {"monthly_searches": None}}})
    res = export_gkp_batches(workspace)
    lines = [line for f in res["files"] for line in Path(f).read_text(encoding="utf-8").splitlines()]
    assert res["missing_count"] == len(lines) == 5
    assert "cps test" not in lines  # asked before, Google had no data
    assert "json tool calculator" in lines and "json tools calculator online free" not in lines
    assert lines[-1] in {"acme app", "board foot"}  # non-tool phrases come last

    answered = {line: {"monthly_searches": 10} for line in [*lines, "cps test"]}
    atomic_write_json(workspace.gkp, {"keywords": answered})
    assert keywords_needing_volume(workspace) == []
    assert export_gkp_batches(workspace)["files"] == []
    assert list(workspace.gkp_batches.glob("*.txt")) == []


def test_other_markets_use_their_own_files() -> None:
    us, canada = config.get_workspace("us", "en"), config.get_workspace("ca", "fr-CA")
    assert us.data_dir == config.DATA_DIR
    assert canada.data_dir.name == "ca-fr"
    assert {us.audited, us.gkp, us.csv}.isdisjoint({canada.audited, canada.gkp, canada.csv})


def test_batches_leave_out_phrases_gemini_rejects(workspace: config.Workspace, monkeypatch) -> None:
    _seed_pool(workspace)
    asked: list[str] = []

    def fake_triage(keywords: dict[str, str]) -> dict[str, dict]:
        asked.extend(keywords)
        return {k: {**heuristic_triage(k), "triage_source": "gemini"} for k in keywords}

    monkeypatch.setattr(volume_mod, "triage_keywords", fake_triage)
    res = export_gkp_batches(workspace)
    assert sorted(asked) == ["acme app", "board foot"]  # clear tool keywords are never questioned
    assert res["dropped_as_not_tools"] == 2


def test_every_topic_is_described_to_gemini() -> None:
    assert set(config.TOPIC_DESCRIPTIONS) == {*config.INDUSTRY_CONFIGS, *config.EXTRA_TOPIC_RPM_USD}


def test_lookup_finds_respelled_and_folded_keywords() -> None:
    lookup = GkpLookup(
        {
            "6 3 wire for generator": {"monthly_searches": 50},
            "ab test calculator": {"monthly_searches": 500},
            "dkim check": {"monthly_searches": 5000},
            "binary to text": {"monthly_searches": 50000},
            "nyt rent vs buy calculator": {"monthly_searches": 7},
            "spf checker tool": {"monthly_searches": None},
            "spf check tool": {"monthly_searches": 9},
        }
    )
    found = {
        k: (lookup.get(k) or {}).get("monthly_searches")
        for k in ("6/3 wire for generator", "a b test calculator", "dkim checker", "rent vs buy calculator nyt")
    }
    assert list(found.values()) == [50, 500, 5000, 7]
    assert lookup.get("text to binary") is None  # the reverse conversion is a different search
    assert lookup.get("spf checker tool") == {"monthly_searches": None}  # an exact answer wins


def test_same_searches_key_needs_bids() -> None:
    entry = {"monthly_searches": 5000, "cpc_low": 33.47, "cpc_high": 464.79}
    assert same_searches_key(entry) == same_searches_key(dict(entry))
    assert same_searches_key({"monthly_searches": 5000}) is None


def test_related_searches_of_too_hard_keywords_are_left_out(workspace: config.Workspace) -> None:
    _seed_pool(workspace)
    wanted = {m["keyword"] for m in keywords_needing_volume(workspace, too_hard=frozenset({"cps test"}))}
    assert "right click cps test" not in wanted
    assert "right click cps test" in {m["keyword"] for m in keywords_needing_volume(workspace)}


def test_planner_ideas_join_the_pool_when_they_name_a_tool(workspace: config.Workspace) -> None:
    entries = {
        "webcam test": {"monthly_searches": 31623, "monthly_searches_min": 10_000},
        "tiny thing calculator": {"monthly_searches": 32, "monthly_searches_min": 10},
        "webcam shop": {"monthly_searches": 31623, "monthly_searches_min": 10_000},
        "no data calculator": {"monthly_searches": None},
    }
    atomic_write_json(workspace.gkp, {"keywords": entries})
    assert [(r["keyword"], r["source"]) for r in load_keyword_pool(workspace)] == [("webcam test", "planner")]


def test_topics_can_use_their_own_modifiers() -> None:
    configs = {"a": {"seeds": ["wheel"], "modifiers": ["spinner"]}, "b": {"seeds": ["jwt"]}}
    queries = [q["query"] for q in build_seed_queries(industry_configs=configs)]
    assert queries[0] == "wheel spinner"
    assert queries[1:] == [f"jwt {m}" for m in config.INTENT_MODIFIERS]
