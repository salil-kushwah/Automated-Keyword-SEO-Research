"""Offline unit tests for all 4 SEO micro-tool pipeline stages, cache, and CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from pytrends.exceptions import TooManyRequestsError

import config
import main as cli
from pipeline.step1_harvest import parse_autocomplete_xml, run_harvest
from pipeline.step2_trends import (
    analyze_interest_series,
    chunk_keywords,
    compute_normalized_interest,
    run_trends_filter,
)
from pipeline.step3_serp_audit import (
    SerpAuditResult,
    extract_serp_summary,
    run_serp_audit,
)
from pipeline.step3b_sitemap_miner import (
    collect_sitemap_candidate_domains,
    parse_robots_sitemaps,
    parse_sitemap_xml,
    run_sitemap_miner,
    slug_url_to_keyword,
)
from pipeline.step4_cluster_export import (
    BlueprintToolPlan,
    NicheCluster,
    SiteBlueprint,
    compute_composite_score,
    rank_opportunities_dataframe,
    run_cluster_and_export,
)
from utils.cache import DiskCache
from utils.filters import is_skipped_domain, matches_blocklist
from utils.llm import generate_structured_json


@pytest.fixture(autouse=True)
def _isolate_runtime_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never read or mutate production data/ or output/ directories."""
    data_dir = tmp_path / "_isolated_data"
    out_dir = tmp_path / "_isolated_output"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "CACHE_DIR", data_dir / "cache")
    monkeypatch.setattr(config, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(config, "RAW_KEYWORDS_PATH", data_dir / "1_raw_keywords.json")
    monkeypatch.setattr(config, "TREND_FILTERED_PATH", data_dir / "2_trend_filtered.json")
    monkeypatch.setattr(config, "AUDITED_OPPORTUNITIES_PATH", data_dir / "3_audited_opportunities.json")
    monkeypatch.setattr(config, "WAVE2_RELATED_KEYWORDS_PATH", data_dir / "3b_wave2_related_keywords.json")
    monkeypatch.setattr(config, "SITEMAP_KEYWORDS_PATH", data_dir / "3c_sitemap_keywords.json")
    monkeypatch.setattr(config, "WAVE2_MERGED_KEYWORDS_PATH", data_dir / "3d_wave2_merged_keywords.json")
    monkeypatch.setattr(config, "WAVE2_TREND_FILTERED_PATH", data_dir / "2_wave2_trend_filtered.json")
    monkeypatch.setattr(config, "WAVE2_AUDITED_OPPORTUNITIES_PATH", data_dir / "3_wave2_audited_opportunities.json")
    monkeypatch.setattr(config, "WINNING_TOOLS_CSV_PATH", out_dir / "winning_tools.csv")
    monkeypatch.setattr(config, "SITE_BLUEPRINT_MD_PATH", out_dir / "site_blueprint.md")


# ---------------------------------------------------------------------------
# Cache tests
# ---------------------------------------------------------------------------


def test_disk_cache_md5_keying_and_namespaces(tmp_path: Path) -> None:
    ac_cache = DiskCache(tmp_path / "cache", namespace="autocomplete")
    serper_cache = DiskCache(tmp_path / "cache", namespace="serper")

    query = "pdf converter without upload"
    expected_md5 = hashlib.md5(query.encode("utf-8")).hexdigest()

    ac_cache.set(query, {"xml": "<toplevel/>"})
    serper_cache.set(query, {"organic": []})

    assert ac_cache.path_for(query).name == f"{expected_md5}.json"
    assert ac_cache.path_for(query) != serper_cache.path_for(query)
    assert ac_cache.get(query) == {"xml": "<toplevel/>"}
    assert serper_cache.get(query) == {"organic": []}
    assert ac_cache.get("nonexistent query") is None


def test_disk_cache_handles_corrupt_json(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache", namespace="serper")
    path = cache.path_for("broken")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    assert cache.get("broken") is None
    assert cache.has("broken") is False


# ---------------------------------------------------------------------------
# Stage 1: Autocomplete harvest tests
# ---------------------------------------------------------------------------


def test_parse_autocomplete_xml_handles_valid_and_invalid() -> None:
    xml_data = """<?xml version="1.0"?>
    <toplevel>
        <CompleteSuggestion><suggestion data="PDF Converter Free"/></CompleteSuggestion>
        <CompleteSuggestion><suggestion data="  pdf converter without upload "/></CompleteSuggestion>
        <CompleteSuggestion><suggestion data=""/></CompleteSuggestion>
    </toplevel>"""
    assert parse_autocomplete_xml(xml_data) == [
        "pdf converter free",
        "pdf converter without upload",
    ]
    assert parse_autocomplete_xml("<broken") == []


def test_step1_harvest_deduplicates_caches_and_rate_limits(tmp_path: Path) -> None:
    xml_a = (
        '<toplevel><CompleteSuggestion><suggestion data="pdf without upload"/>'
        '</CompleteSuggestion><CompleteSuggestion><suggestion data="merge pdf offline"/>'
        "</CompleteSuggestion></toplevel>"
    )
    xml_b = (
        '<toplevel><CompleteSuggestion><suggestion data="merge pdf offline"/>'
        '</CompleteSuggestion><CompleteSuggestion><suggestion data="pdf converter free"/>'
        "</CompleteSuggestion></toplevel>"
    )

    mock_session = MagicMock()
    resp_a = MagicMock(text=xml_a)
    resp_b = MagicMock(text=xml_b)
    mock_session.get.side_effect = [resp_a, resp_b]

    out_path = tmp_path / "1_raw_keywords.json"
    cache_dir = tmp_path / "cache"

    with patch("pipeline.step1_harvest.time.sleep") as mock_sleep:
        res1 = run_harvest(
            output_path=out_path,
            cache_dir=cache_dir,
            seeds=["pdf"],
            modifiers=["without upload", "converter"],
            session=mock_session,
            delay_sec=0.5,
        )

    assert res1["network_calls"] == 2
    assert res1["cache_hits"] == 0
    assert res1["total_unique_keywords"] == 3
    assert mock_sleep.call_count == 2
    mock_sleep.assert_called_with(0.5)

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    merge_row = next(r for r in saved["keywords"] if r["keyword"] == "merge pdf offline")
    assert len(merge_row["source_queries"]) == 2

    # Second run should hit MD5 disk cache with 0 HTTP requests and 0 sleeps.
    mock_session.get.reset_mock()
    with patch("pipeline.step1_harvest.time.sleep") as mock_sleep_2:
        res2 = run_harvest(
            output_path=out_path,
            cache_dir=cache_dir,
            seeds=["pdf"],
            modifiers=["without upload", "converter"],
            session=mock_session,
            delay_sec=0.5,
        )

    assert res2["cache_hits"] == 2
    assert res2["network_calls"] == 0
    mock_session.get.assert_not_called()
    mock_sleep_2.assert_not_called()


# ---------------------------------------------------------------------------
# Stage 2: Google Trends demand & slope filter tests
# ---------------------------------------------------------------------------


def test_analyze_interest_series_trends() -> None:
    growing = analyze_interest_series([10, 15, 20, 30, 40, 50])
    stable = analyze_interest_series([40, 41, 39, 40, 41, 40])
    declining = analyze_interest_series([60, 50, 40, 30, 20, 10])
    dead = analyze_interest_series([0, 0, 0, 0])

    assert growing["trend_slope"] == "growing"
    assert growing["avg_interest"] == 27.5
    assert stable["trend_slope"] == "stable"
    assert declining["trend_slope"] == "declining"
    assert dead["avg_interest"] == 0.0


def test_chunk_keywords_batches_of_four() -> None:
    items = [{"keyword": f"kw-{i}"} for i in range(10)]
    batches = chunk_keywords(items)
    assert config.TRENDS_BATCH_SIZE == 4
    assert [len(b) for b in batches] == [4, 4, 2]


def test_compute_normalized_interest_benchmark_scaling() -> None:
    assert compute_normalized_interest(25.0, 50.0) == 25.0
    assert compute_normalized_interest(50.0, 50.0) == 50.0
    assert compute_normalized_interest(120.0, 20.0) == 100.0  # capped at 100.0
    assert compute_normalized_interest(14.5, 0.0) == 14.5     # zero-benchmark fallback


def test_step2_trends_filters_dead_and_resumes_after_429(tmp_path: Path) -> None:
    raw_path = tmp_path / "1_raw_keywords.json"
    out_path = tmp_path / "2_trend_filtered.json"
    cache_dir = tmp_path / "cache"

    raw_keywords = [
        {"keyword": "json formatter offline", "seed": "json", "modifier": "without upload"},
        {"keyword": "dead zero tool", "seed": "json", "modifier": "bulk"},
        {"keyword": "regex tester live", "seed": "regex", "modifier": "checker"},
        {"keyword": "ssl expiry checker", "seed": "ssl", "modifier": "checker"},
        {"keyword": "dns propagation bulk", "seed": "dns", "modifier": "bulk"},
        {"keyword": "stripe fee calculator", "seed": "stripe fee", "modifier": "calculator"},
    ]
    raw_path.write_text(json.dumps({"keywords": raw_keywords}), encoding="utf-8")

    dates = pd.date_range("2022-01-01", periods=6, freq="YS")
    df_batch_1 = pd.DataFrame(
        {
            "json formatter offline": [20, 25, 30, 35, 40, 45],
            "dead zero tool": [0, 0, 0, 0, 0, 0],
            "regex tester live": [50, 50, 51, 49, 50, 50],
            "ssl expiry checker": [30, 28, 25, 22, 18, 15],
            "regex tester": [20, 20, 20, 20, 20, 20],
            "isPartial": [False] * 5 + [True],
        },
        index=dates,
    )
    df_batch_2 = pd.DataFrame(
        {
            "dns propagation bulk": [15, 16, 17, 18, 19, 20],
            "stripe fee calculator": [35, 40, 45, 50, 55, 60],
            "regex tester": [20, 20, 20, 20, 20, 20],
            "isPartial": [False] * 6,
        },
        index=dates,
    )

    mock_client = MagicMock()
    # Batch 1 succeeds, Batch 2 hits 429 on initial try + 2 retries -> triggers graceful save.
    rate_err = TooManyRequestsError.from_response(SimpleNamespace(status_code=429, text="rate limited"))
    mock_client.interest_over_time.side_effect = [df_batch_1, rate_err, rate_err, rate_err]

    with patch("pipeline.step2_trends.time.sleep") as mock_sleep:
        partial_res = run_trends_filter(
            input_path=raw_path,
            output_path=out_path,
            cache_dir=cache_dir,
            min_avg_interest=5.0,
            trendreq_factory=lambda: mock_client,
            delay_sec=2.0,
            max_retries=2,
            backoff_base_sec=4.0,
        )

    assert partial_res["partial"] is True
    assert partial_res["completed_batches"] == 1
    assert partial_res["total_batches"] == 2
    assert partial_res["surviving_count"] == 3  # dead zero tool filtered out
    # Verify benchmark was passed to build_payload and normalized_interest stored
    first_kw_list = mock_client.build_payload.call_args_list[0].kwargs["kw_list"]
    assert config.DEFAULT_TRENDS_BENCHMARK in first_kw_list
    assert len(first_kw_list) == 5
    # Verify exponential backoff sleeps (2.0 before call + 4.0 + 8.0 backoff)
    sleep_args = [call.args[0] for call in mock_sleep.call_args_list]
    assert 2.0 in sleep_args
    assert 4.0 in sleep_args
    assert 8.0 in sleep_args

    # Resume run: Batch 1 must come from cache, Batch 2 succeeds now!
    mock_client.reset_mock()
    mock_client.interest_over_time.side_effect = [df_batch_2]

    with patch("pipeline.step2_trends.time.sleep") as mock_sleep_2:
        resumed = run_trends_filter(
            input_path=raw_path,
            output_path=out_path,
            cache_dir=cache_dir,
            min_avg_interest=5.0,
            trendreq_factory=lambda: mock_client,
            delay_sec=2.0,
            max_retries=2,
            backoff_base_sec=4.0,
        )

    assert resumed["partial"] is False
    assert resumed["cache_hits"] == 1
    assert resumed["network_calls"] == 1
    assert resumed["surviving_count"] == 5
    stripe_rec = next(c for c in resumed["candidates"] if c["keyword"] == "stripe fee calculator")
    # stripe avg = 47.5, benchmark avg = 20.0 -> min(100, round((47.5/20.0)*50, 2)) = 100.0
    assert stripe_rec["avg_interest"] == 47.5
    assert stripe_rec["normalized_interest"] == 100.0
    mock_sleep_2.assert_called_once_with(2.0)


def test_step2_trends_rescues_masked_keywords(tmp_path: Path) -> None:
    raw_path = tmp_path / "1_raw_keywords.json"
    out_path = tmp_path / "2_trend_filtered.json"
    cache_dir = tmp_path / "cache"

    raw_keywords = [
        {"keyword": "pdf converter", "seed": "pdf", "modifier": "converter"},
        {"keyword": "stripe fee calculator", "seed": "stripe fee", "modifier": "calculator"},
        {"keyword": "bulk ssl expiry checker", "seed": "ssl", "modifier": "bulk"},
    ]
    raw_path.write_text(json.dumps({"keywords": raw_keywords}), encoding="utf-8")

    dates = pd.date_range("2022-01-01", periods=6, freq="YS")
    # Pass 1: mega head term hits 100 and compresses niche tools to 0.
    df_pass_1 = pd.DataFrame(
        {
            "pdf converter": [80, 85, 90, 95, 100, 100],
            "stripe fee calculator": [0, 0, 0, 0, 0, 0],
            "bulk ssl expiry checker": [0, 0, 0, 0, 0, 0],
            "regex tester": [10, 10, 10, 10, 10, 10],
            "isPartial": [False] * 6,
        },
        index=dates,
    )
    # Rescue pass: without "pdf converter", the niche tools show real demand.
    df_rescue = pd.DataFrame(
        {
            "stripe fee calculator": [20, 25, 30, 35, 40, 50],
            "bulk ssl expiry checker": [10, 12, 15, 18, 20, 25],
            "regex tester": [20, 20, 20, 20, 20, 20],
            "isPartial": [False] * 6,
        },
        index=dates,
    )

    mock_client = MagicMock()
    mock_client.interest_over_time.side_effect = [df_pass_1, df_rescue]

    with patch("pipeline.step2_trends.time.sleep"):
        result = run_trends_filter(
            input_path=raw_path,
            output_path=out_path,
            cache_dir=cache_dir,
            min_avg_interest=1.0,
            trendreq_factory=lambda: mock_client,
            delay_sec=0.0,
            rescue_passes=1,
            masked_sibling_peak=75.0,
        )

    assert result["partial"] is False
    assert result["rescued_count"] == 2
    assert result["surviving_count"] == 3
    rescued_kws = {c["keyword"] for c in result["candidates"] if c.get("rescued_from_batch_masking")}
    assert rescued_kws == {"stripe fee calculator", "bulk ssl expiry checker"}


# ---------------------------------------------------------------------------
# Stage 3: Serper.dev + Gemini SERP audit tests
# ---------------------------------------------------------------------------


def test_extract_serp_summary_extracts_top5_and_widgets() -> None:
    raw = {
        "answerBox": {"title": "Calculator", "answer": "42"},
        "knowledgeGraph": {"title": "JSON", "type": "File format"},
        "organic": [
            {
                "position": i,
                "title": f"Result {i}",
                "link": f"https://example{i}.com/tool",
                "snippet": f"Snippet {i}",
            }
            for i in range(1, 8)
        ],
    }
    summary = extract_serp_summary(raw)
    assert summary["has_answer_box"] is True
    assert summary["has_knowledge_graph"] is True
    assert len(summary["organic_results"]) == 5
    assert summary["organic_results"][0]["domain"] == "example1.com"


def test_step3_serp_audit_respects_cap_and_separate_caches(tmp_path: Path) -> None:
    trend_path = tmp_path / "2_trend_filtered.json"
    out_path = tmp_path / "3_audited_opportunities.json"
    cache_dir = tmp_path / "cache"

    candidates = [
        {"keyword": "stripe fee calculator", "avg_interest": 48.0, "peak_interest": 60.0, "trend_slope": "growing", "trend_slope_value": 0.25},
        {"keyword": "pdf without upload", "avg_interest": 35.0, "peak_interest": 45.0, "trend_slope": "stable", "trend_slope_value": 0.01},
        {"keyword": "should be capped out", "avg_interest": 10.0, "peak_interest": 15.0, "trend_slope": "stable", "trend_slope_value": 0.0},
    ]
    trend_path.write_text(json.dumps({"candidates": candidates}), encoding="utf-8")

    serper_resp = MagicMock()
    serper_resp.json.return_value = {
        "organic": [
            {
                "position": 1,
                "title": "Reddit discussion on stripe fees",
                "link": "https://www.reddit.com/r/saas/comments/abc",
                "snippet": "Anyone have a clean calculator?",
            }
        ]
    }
    mock_session = MagicMock()
    mock_session.post.return_value = serper_resp

    def fake_generate_content(*, model, contents, config):
        # Extract target keyword from prompt so each item returns a valid SerpAuditResult.
        kw = contents.split("Target keyword: ")[1].splitlines()[0].strip()
        audit = SerpAuditResult(
            keyword=kw,
            has_clear_tool_intent=True,
            google_widget_blocks_clicks=False,
            weak_serp_score=9 if "stripe" in kw else 8,
            weakness_reasons=["Reddit thread in top 5"],
            estimated_rpm_tier="High" if "stripe" in kw else "Medium",
            execution_type="Client-Side",
            verdict="BUILD",
        )
        return SimpleNamespace(parsed=audit, text=audit.model_dump_json())

    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = fake_generate_content

    with patch("pipeline.step3_serp_audit.time.sleep") as mock_sleep:
        res1 = run_serp_audit(
            input_path=trend_path,
            output_path=out_path,
            wave2_output_path=tmp_path / "3b_wave2.json",
            cache_dir=cache_dir,
            max_candidates=2,
            serper_api_key="test-serper-key",
            gemini_api_key="test-gemini-key",
            session=mock_session,
            genai_client_factory=lambda _: mock_genai,
        )

    assert res1["audited_count"] == 2
    assert res1["serper_calls"] == 2
    assert res1["gemini_calls"] == 2
    assert res1["build_count"] == 2
    assert mock_sleep.call_count == 2
    mock_sleep.assert_called_with(config.GEMINI_DELAY_SEC)

    # Cached Gemini re-run must not sleep or invoke Gemini.
    mock_genai.models.generate_content.reset_mock()
    with patch("pipeline.step3_serp_audit.time.sleep") as mock_sleep_cached:
        res_cached = run_serp_audit(
            input_path=trend_path,
            output_path=out_path,
            wave2_output_path=tmp_path / "3b_wave2.json",
            cache_dir=cache_dir,
            max_candidates=2,
            serper_api_key="test-serper-key",
            gemini_api_key="test-gemini-key",
            session=mock_session,
            genai_client_factory=lambda _: mock_genai,
        )
    assert res_cached["gemini_cache_hits"] == 2
    assert res_cached["gemini_calls"] == 0
    mock_sleep_cached.assert_not_called()

    # Simulate prompt tweak by clearing ONLY gemini cache; Serper cache must remain hit!
    for file in (cache_dir / "gemini").glob("*.json"):
        file.unlink()
    mock_session.post.reset_mock()
    mock_genai.models.generate_content.reset_mock()

    with patch("pipeline.step3_serp_audit.time.sleep") as mock_sleep_tweak:
        res2 = run_serp_audit(
            input_path=trend_path,
            output_path=out_path,
            wave2_output_path=tmp_path / "3b_wave2.json",
            cache_dir=cache_dir,
            max_candidates=2,
            serper_api_key="test-serper-key",
            gemini_api_key="test-gemini-key",
            session=mock_session,
            genai_client_factory=lambda _: mock_genai,
        )

    assert res2["serper_cache_hits"] == 2
    assert res2["serper_calls"] == 0
    assert res2["gemini_calls"] == 2
    assert mock_sleep_tweak.call_count == 2
    mock_session.post.assert_not_called()


def test_step3_prompt_v2_and_tool_intent_guardrail(tmp_path: Path) -> None:
    from pipeline.step3_serp_audit import SERP_AUDIT_PROMPT_VERSION, audit_serp_with_gemini, build_serp_audit_prompt

    assert SERP_AUDIT_PROMPT_VERSION == "v2"
    prompt = build_serp_audit_prompt("ssl tax rate", {"organic_results": []})
    assert "has_clear_tool_intent=false" in prompt
    assert "ssl tax rate" in prompt

    # Even if a mocked LLM returns verdict="BUILD" with has_clear_tool_intent=False, guardrail forces SKIP.
    inconsistent_audit = SerpAuditResult(
        keyword="ssl tax rate",
        has_clear_tool_intent=False,
        google_widget_blocks_clicks=False,
        weak_serp_score=8,
        weakness_reasons=["Government tax authority homonym"],
        estimated_rpm_tier="High",
        execution_type="Client-Side",
        verdict="BUILD",
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=inconsistent_audit,
        text=inconsistent_audit.model_dump_json(),
    )
    cache = DiskCache(tmp_path / "cache", namespace="gemini")
    result, from_cache, _ = audit_serp_with_gemini(
        keyword="ssl tax rate",
        serp_summary={"organic_results": []},
        cache=cache,
        client=mock_client,
    )
    assert from_cache is False
    assert result.has_clear_tool_intent is False
    assert result.verdict == "SKIP"


def test_llm_daily_quota_fallback_model() -> None:
    expected = SerpAuditResult(
        keyword="jwt decoder",
        has_clear_tool_intent=True,
        google_widget_blocks_clicks=False,
        weak_serp_score=8,
        weakness_reasons=["Forum thread"],
        estimated_rpm_tier="High",
        execution_type="Client-Side",
        verdict="BUILD",
    )
    mock_client = MagicMock()
    rpd_err = RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    mock_client.models.generate_content.side_effect = [
        rpd_err,
        SimpleNamespace(parsed=expected, text=expected.model_dump_json()),
    ]

    with patch("utils.llm.time.sleep") as mock_sleep:
        result, _ = generate_structured_json(
            prompt="test",
            schema=SerpAuditResult,
            model_name="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite"],
            temperature=0.1,
            api_key="test-key",
            client=mock_client,
        )

    assert result.keyword == "jwt decoder"
    assert mock_client.models.generate_content.call_args_list[0].kwargs["model"] == "gemini-3.5-flash-lite"
    assert mock_client.models.generate_content.call_args_list[1].kwargs["model"] == "gemini-3.1-flash-lite"
    mock_sleep.assert_not_called()


def test_llm_retry_on_429_exponential_backoff() -> None:
    expected = SerpAuditResult(
        keyword="jwt decoder",
        has_clear_tool_intent=True,
        google_widget_blocks_clicks=False,
        weak_serp_score=8,
        weakness_reasons=["Forum thread"],
        estimated_rpm_tier="High",
        execution_type="Client-Side",
        verdict="BUILD",
    )
    mock_client = MagicMock()
    err_429 = RuntimeError("429 RESOURCE_EXHAUSTED")
    mock_client.models.generate_content.side_effect = [
        err_429,
        err_429,
        err_429,
        SimpleNamespace(parsed=expected, text=expected.model_dump_json()),
    ]

    with patch("utils.llm.time.sleep") as mock_sleep:
        result, _ = generate_structured_json(
            prompt="test",
            schema=SerpAuditResult,
            model_name=config.GEMINI_MODEL,
            temperature=0.1,
            api_key="test-key",
            client=mock_client,
            backoff_base_sec=5.0,
        )

    assert result.keyword == "jwt decoder"
    assert [c.args[0] for c in mock_sleep.call_args_list] == [5.0, 10.0, 20.0]

    # Exceeding 3 retries raises the error.
    mock_client.models.generate_content.side_effect = [err_429, err_429, err_429, err_429]
    with patch("utils.llm.time.sleep"), pytest.raises(RuntimeError, match="429"):
        generate_structured_json(
            prompt="test",
            schema=SerpAuditResult,
            model_name=config.GEMINI_MODEL,
            temperature=0.1,
            api_key="test-key",
            client=mock_client,
            backoff_base_sec=1.0,
        )


# ---------------------------------------------------------------------------
# Stage 4: Pandas ranking & Gemini blueprint export tests
# ---------------------------------------------------------------------------


def test_step4_ranking_and_blueprint_export(tmp_path: Path) -> None:
    audited_path = tmp_path / "3_audited_opportunities.json"
    csv_path = tmp_path / "output" / "winning_tools.csv"
    md_path = tmp_path / "output" / "site_blueprint.md"
    cache_dir = tmp_path / "cache"

    opportunities = [
        {
            "keyword": "widget blocked calc",
            "avg_interest": 80.0,
            "peak_interest": 100.0,
            "trend_slope": "stable",
            "trend_slope_value": 0.01,
            "has_answer_box": True,
            "has_knowledge_graph": False,
            "top_domains": ["google.com"],
            "seed": "calc",
            "modifier": "calculator",
            "audit": {
                "keyword": "widget blocked calc",
                "google_widget_blocks_clicks": True,
                "weak_serp_score": 4,
                "weakness_reasons": ["Google AnswerBox solves directly"],
                "estimated_rpm_tier": "Low",
                "execution_type": "Client-Side",
                "verdict": "SKIP",
            },
        },
        {
            "keyword": "stripe fee calculator",
            "avg_interest": 50.0,
            "peak_interest": 65.0,
            "trend_slope": "growing",
            "trend_slope_value": 0.25,
            "has_answer_box": False,
            "has_knowledge_graph": False,
            "top_domains": ["reddit.com", "blog.example.com"],
            "seed": "stripe fee",
            "modifier": "calculator",
            "audit": {
                "keyword": "stripe fee calculator",
                "google_widget_blocks_clicks": False,
                "weak_serp_score": 9,
                "weakness_reasons": ["Reddit thread in top 5", "Outdated blog post"],
                "estimated_rpm_tier": "High",
                "execution_type": "Client-Side",
                "verdict": "BUILD",
            },
        },
        {
            "keyword": "bulk dns checker",
            "avg_interest": 30.0,
            "peak_interest": 40.0,
            "trend_slope": "stable",
            "trend_slope_value": 0.02,
            "has_answer_box": False,
            "has_knowledge_graph": False,
            "top_domains": ["forum.example.org"],
            "seed": "dns",
            "modifier": "bulk",
            "audit": {
                "keyword": "bulk dns checker",
                "google_widget_blocks_clicks": False,
                "weak_serp_score": 7,
                "weakness_reasons": ["Forum thread in top 5"],
                "estimated_rpm_tier": "Medium",
                "execution_type": "Oracle-Backend",
                "verdict": "BUILD",
            },
        },
    ]
    audited_path.write_text(json.dumps({"opportunities": opportunities}), encoding="utf-8")

    blueprint = SiteBlueprint(
        executive_summary="Focus first on client-side fintech calculators with weak SERPs.",
        clusters=[
            NicheCluster(
                niche_name="Creator & SaaS Fee Calculators",
                site_concept="Zero-bloat browser calculators for SaaS founders.",
                target_audience="Indie hackers and e-commerce sellers",
                primary_rpm_tier="High",
                monetization_strategy="B2B fintech affiliate links & Mediavine/Raptive display ads",
                shared_architecture="Static Next.js / vanilla TS deployed on Cloudflare Pages",
                internal_linking_strategy="Cross-link Stripe, PayPal, and tax fee calculators via sidebar",
                tools=[
                    BlueprintToolPlan(
                        keyword="stripe fee calculator",
                        tool_name="Stripe Fee & Reverse Payout Calculator",
                        execution_type="Client-Side",
                        mvp_scope="Instant fee + reverse pass-through calculator",
                        differentiator="Country-specific card rates without signups",
                    )
                ],
            )
        ],
        recommended_build_order=["stripe fee calculator", "bulk dns checker"],
    )

    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        parsed=blueprint,
        text=blueprint.model_dump_json(),
    )

    res = run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        cache_dir=cache_dir,
        top_n=20,
        gemini_api_key="test-gemini-key",
        genai_client_factory=lambda _: mock_genai,
    )

    assert res["total_ranked"] == 3
    assert res["top_blueprint_count"] == 2  # SKIP row excluded from blueprint
    assert res["cluster_count"] == 1
    assert csv_path.exists()
    assert md_path.exists()

    df = pd.read_csv(csv_path)
    assert list(df["keyword"]) == [
        "stripe fee calculator",
        "bulk dns checker",
        "widget blocked calc",
    ]
    assert list(df["rank"]) == [1, 2, 3]
    assert "normalized_interest" in df.columns

    # Verify prompt passed to Gemini only contains BUILD tools, not SKIP.
    prompt_arg = mock_genai.models.generate_content.call_args.kwargs["contents"]
    assert "stripe fee calculator" in prompt_arg
    assert "bulk dns checker" in prompt_arg
    assert "widget blocked calc" not in prompt_arg

    md_text = md_path.read_text(encoding="utf-8")
    assert "Creator & SaaS Fee Calculators" in md_text
    assert "`stripe fee calculator`" in md_text
    assert "widget blocked calc" not in md_text
    assert "No search volume or keyword difficulty metrics were fabricated" in md_text


def test_step4_empty_build_df_and_rebalanced_weights(tmp_path: Path) -> None:
    assert config.SCORE_WEIGHT_WEAK_SERP == 0.75
    assert config.SCORE_WEIGHT_DEMAND == 0.10
    assert config.GEMINI_DELAY_SEC == 4.0
    assert config.MAX_SERP_CANDIDATES_PER_INDUSTRY == 25
    assert config.TOP_BLUEPRINT_COUNT == 30
    assert len(config.INDUSTRY_CONFIGS) == 9
    assert config.INDUSTRY_CONFIGS["fintech_freelance"]["benchmark"] == "stripe fee calculator"

    score = compute_composite_score(
        {
            "weak_serp_score": 8,
            "normalized_interest": 40.0,
            "avg_interest": 10.0,
            "trend_slope": "growing",
            "estimated_rpm_tier": "High",
            "execution_type": "Client-Side",
            "google_widget_blocks_clicks": False,
            "verdict": "BUILD",
        }
    )
    # 8*10*0.75 + 40*0.10 + 10 + 12 + 5 = 60 + 4 + 27 = 91.0
    assert score == 91.0

    audited_path = tmp_path / "3_audited_opportunities.json"
    csv_path = tmp_path / "output" / "winning_tools.csv"
    md_path = tmp_path / "output" / "site_blueprint.md"
    cache_dir = tmp_path / "cache"

    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "keyword": "blocked calc",
                        "normalized_interest": 60.0,
                        "avg_interest": 60.0,
                        "peak_interest": 100.0,
                        "trend_slope": "stable",
                        "trend_slope_value": 0.0,
                        "has_answer_box": True,
                        "has_knowledge_graph": False,
                        "top_domains": ["google.com"],
                        "seed": "calc",
                        "modifier": "calculator",
                        "audit": {
                            "keyword": "blocked calc",
                            "google_widget_blocks_clicks": True,
                            "weak_serp_score": 2,
                            "weakness_reasons": ["Google widget"],
                            "estimated_rpm_tier": "Low",
                            "execution_type": "Client-Side",
                            "verdict": "SKIP",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    mock_genai = MagicMock()
    res = run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        cache_dir=cache_dir,
        gemini_api_key="test-gemini-key",
        genai_client_factory=lambda _: mock_genai,
    )

    assert res["total_ranked"] == 1
    assert res["top_blueprint_count"] == 0
    assert res["cluster_count"] == 0
    mock_genai.models.generate_content.assert_not_called()
    assert pd.read_csv(csv_path)["keyword"].tolist() == ["blocked calc"]
    assert "No BUILD-verdict tools available" in md_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI runner & --dry-run tests
# ---------------------------------------------------------------------------


def test_cli_dry_run_makes_zero_external_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(config, "RAW_KEYWORDS_PATH", tmp_path / "data" / "1_raw_keywords.json")
    monkeypatch.setattr(config, "TREND_FILTERED_PATH", tmp_path / "data" / "2_trend_filtered.json")
    monkeypatch.setattr(config, "AUDITED_OPPORTUNITIES_PATH", tmp_path / "data" / "3_audited_opportunities.json")

    with (
        patch("requests.Session.get", side_effect=AssertionError("Network GET not allowed in dry-run")),
        patch("requests.Session.post", side_effect=AssertionError("Network POST not allowed in dry-run")),
    ):
        exit_code = cli.main(["--step", "all", "--dry-run"])

    assert exit_code == 0
    assert not (tmp_path / "data" / "1_raw_keywords.json").exists()


def test_cli_step_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_step1 = MagicMock(return_value={"total_unique_keywords": 10, "junk_filtered_count": 2, "cache_hits": 0, "network_calls": 2})
    monkeypatch.setattr(cli, "run_harvest", mock_step1)

    exit_code = cli.main(["--step", "1", "--industry", "dev_ai", "--deep"])
    assert exit_code == 0
    mock_step1.assert_called_once_with(industry="dev_ai", deep=True)


# ---------------------------------------------------------------------------
# Multi-industry, blocklist, relatedSearches, sitemap miner & wave2 tests
# ---------------------------------------------------------------------------


def test_pre_serp_blocklist_filtering(tmp_path: Path) -> None:
    assert matches_blocklist("stripe fee login") is True
    assert matches_blocklist("pdf not uploading to drive") is True
    assert matches_blocklist("dmarc review 2026") is True
    assert matches_blocklist("prefix calculator") is False  # word boundary avoids matching 'fix'
    assert matches_blocklist("jwt token generator") is False

    xml_payload = (
        '<toplevel>'
        '<CompleteSuggestion><suggestion data="jwt generator"/></CompleteSuggestion>'
        '<CompleteSuggestion><suggestion data="jwt login error"/></CompleteSuggestion>'
        '<CompleteSuggestion><suggestion data="jwt tutorial course"/></CompleteSuggestion>'
        '<CompleteSuggestion><suggestion data="jwt decoder online"/></CompleteSuggestion>'
        '</toplevel>'
    )
    mock_session = MagicMock()
    mock_session.get.return_value = MagicMock(text=xml_payload)

    res = run_harvest(
        output_path=tmp_path / "1_raw.json",
        cache_dir=tmp_path / "cache",
        industry="dev_ai",
        seeds=["jwt"],
        modifiers=["generator"],
        session=mock_session,
        delay_sec=0.0,
    )
    assert res["junk_filtered_count"] == 2
    assert res["total_unique_keywords"] == 2
    assert {k["keyword"] for k in res["keywords"]} == {"jwt generator", "jwt decoder online"}
    assert all(k["industry"] == "dev_ai" for k in res["keywords"])


def test_step1_deep_platform_expansion(tmp_path: Path) -> None:
    xml_hop1 = (
        '<toplevel>'
        '<CompleteSuggestion><suggestion data="jwt generator"/></CompleteSuggestion>'
        '<CompleteSuggestion><suggestion data="jwt validator"/></CompleteSuggestion>'
        '<CompleteSuggestion><suggestion data="jwt decoder"/></CompleteSuggestion>'
        '<CompleteSuggestion><suggestion data="jwt inspector"/></CompleteSuggestion>'
        '</toplevel>'
    )
    xml_hop2 = '<toplevel><CompleteSuggestion><suggestion data="jwt generator for shopify"/></CompleteSuggestion></toplevel>'
    mock_session = MagicMock()
    # 1 initial query + 3 top keywords * 7 DEEP_PLATFORM_MODIFIERS = 21 hop2 queries
    mock_session.get.side_effect = [MagicMock(text=xml_hop1)] + [MagicMock(text=xml_hop2)] * 21

    res = run_harvest(
        output_path=tmp_path / "1_raw.json",
        cache_dir=tmp_path / "cache",
        industry="dev_ai",
        deep=True,
        seeds=["jwt"],
        modifiers=["generator"],
        session=mock_session,
        delay_sec=0.0,
    )
    assert res["deep_mode"] is True
    assert res["deep_queries_executed"] == 21
    assert any(k["keyword"] == "jwt generator for shopify" and k["hop"] == 2 for k in res["keywords"])


def test_step2_per_industry_benchmark_normalization(tmp_path: Path) -> None:
    raw_path = tmp_path / "1_raw.json"
    out_path = tmp_path / "2_trends.json"
    cache_dir = tmp_path / "cache"

    raw_path.write_text(
        json.dumps(
            {
                "keywords": [
                    {"keyword": "jwt generator", "industry": "dev_ai", "seed": "jwt", "modifier": "generator"},
                    {"keyword": "paypal fee check", "industry": "fintech_freelance", "seed": "paypal fee", "modifier": "checker"},
                ]
            }
        ),
        encoding="utf-8",
    )

    dates = pd.date_range("2022-01-01", periods=4, freq="YS")
    df_dev = pd.DataFrame(
        {
            "jwt generator": [20, 20, 20, 20],
            "regex tester": [40, 40, 40, 40],  # dev_ai benchmark
            "isPartial": [False] * 4,
        },
        index=dates,
    )
    df_fin = pd.DataFrame(
        {
            "paypal fee check": [15, 15, 15, 15],
            "stripe fee calculator": [30, 30, 30, 30],  # fintech_freelance benchmark
            "isPartial": [False] * 4,
        },
        index=dates,
    )

    mock_client = MagicMock()
    mock_client.interest_over_time.side_effect = [df_dev, df_fin]

    with patch("pipeline.step2_trends.time.sleep"):
        res = run_trends_filter(
            input_path=raw_path,
            output_path=out_path,
            cache_dir=cache_dir,
            min_avg_interest=1.0,
            trendreq_factory=lambda: mock_client,
            delay_sec=0.0,
        )

    assert res["surviving_count"] == 2
    kw_lists = [call.kwargs["kw_list"] for call in mock_client.build_payload.call_args_list]
    assert ["jwt generator", "regex tester"] in kw_lists
    assert ["paypal fee check", "stripe fee calculator"] in kw_lists
    # Both equal 50% of their respective benchmarks -> normalized_interest = 25.0 each
    assert all(c["normalized_interest"] == 25.0 for c in res["candidates"])


def test_step3_per_industry_cap_and_related_searches_extraction(tmp_path: Path) -> None:
    trend_path = tmp_path / "2_trends.json"
    out_path = tmp_path / "3_audited.json"
    wave2_path = tmp_path / "3b_wave2.json"
    cache_dir = tmp_path / "cache"

    candidates = [
        {"keyword": "dev tool 1", "industry": "dev_ai", "normalized_interest": 30.0, "avg_interest": 30.0, "peak_interest": 50.0, "trend_slope": "growing", "trend_slope_value": 0.2},
        {"keyword": "dev tool 2", "industry": "dev_ai", "normalized_interest": 20.0, "avg_interest": 20.0, "peak_interest": 40.0, "trend_slope": "stable", "trend_slope_value": 0.0},
        {"keyword": "fin tool 1", "industry": "fintech_freelance", "normalized_interest": 25.0, "avg_interest": 25.0, "peak_interest": 45.0, "trend_slope": "growing", "trend_slope_value": 0.3},
        {"keyword": "fin tool 2", "industry": "fintech_freelance", "normalized_interest": 10.0, "avg_interest": 10.0, "peak_interest": 20.0, "trend_slope": "stable", "trend_slope_value": 0.0},
    ]
    trend_path.write_text(json.dumps({"candidates": candidates}), encoding="utf-8")

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        MagicMock(
            json=lambda: {
                "organic": [{"position": 1, "title": "Blog", "link": "https://indie.dev/jwt", "snippet": "..."}],
                "relatedSearches": [
                    {"query": "jwt payload decoder"},
                    {"query": "jwt login error"},  # blocked by PRE_SERP_BLOCKLIST_PATTERNS
                ],
                "peopleAlsoAsk": [{"question": "How do I decode a JWT?"}],
            }
        ),
        MagicMock(
            json=lambda: {
                "organic": [{"position": 1, "title": "Yotpo", "link": "https://indie-fin.com/stripe", "snippet": "..."}],
                "relatedSearches": [{"query": "stripe payout calculator"}],
            }
        ),
    ]

    def fake_gen(*, model, contents, config):
        kw = contents.split("Target keyword: ")[1].splitlines()[0].strip()
        verdict = "BUILD" if kw == "dev tool 1" else "SKIP"
        audit = SerpAuditResult(
            keyword=kw,
            has_clear_tool_intent=(verdict == "BUILD"),
            google_widget_blocks_clicks=False,
            weak_serp_score=8 if verdict == "BUILD" else 3,
            weakness_reasons=["Weak SERP"],
            estimated_rpm_tier="High",
            execution_type="Client-Side",
            verdict=verdict,
        )
        return SimpleNamespace(parsed=audit, text=audit.model_dump_json())

    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = fake_gen

    res = run_serp_audit(
        input_path=trend_path,
        output_path=out_path,
        wave2_output_path=wave2_path,
        cache_dir=cache_dir,
        max_per_industry=1,  # 1 per industry -> 2 total (dev tool 1 + fin tool 1)
        serper_api_key="test-key",
        gemini_api_key="test-key",
        session=mock_session,
        genai_client_factory=lambda _: mock_genai,
        gemini_delay_sec=0.0,
    )

    assert res["audited_count"] == 2
    assert res["build_count"] == 1
    assert res["wave2_related_count"] == 1
    wave2_data = json.loads(wave2_path.read_text(encoding="utf-8"))
    # Only BUILD opportunity's non-blocked relatedSearch survives ('stripe payout calculator' belongs to SKIP).
    assert [k["keyword"] for k in wave2_data["keywords"]] == ["jwt payload decoder"]
    assert wave2_data["keywords"][0]["industry"] == "dev_ai"


def test_step3b_sitemap_miner_xml_robots_and_slugs(tmp_path: Path) -> None:
    assert is_skipped_domain("www.adobe.com") is True
    assert is_skipped_domain("docs.github.com") is True
    assert is_skipped_domain("help.fiverr.com") is True
    assert is_skipped_domain("support.google.com") is True
    assert is_skipped_domain("indiecalc.io") is False

    assert slug_url_to_keyword("https://indiecalc.io/stripe-international-fee-calculator") == "stripe international fee calculator"
    assert slug_url_to_keyword("https://indiecalc.io/blog/how-to-build-tools") is None
    assert slug_url_to_keyword("https://indiecalc.io/hc/en-us/articles/360010140357-phone-verification") is None
    assert slug_url_to_keyword("https://indiecalc.io/creaci%c3%b3n-de-un-servicio") is None
    assert slug_url_to_keyword("https://indiecalc.io/privacy-policy") is None
    assert slug_url_to_keyword("https://indiecalc.io/stripe-login-error") is None

    sitemap_index_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://indiecalc.io/sitemap-tools.xml</loc></sitemap>
      <sitemap><loc>https://indiecalc.io/sitemap-extra.xml</loc></sitemap>
      <sitemap><loc>https://indiecalc.io/sitemap-ignored3.xml</loc></sitemap>
    </sitemapindex>"""
    child_xml_1 = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://indiecalc.io/stripe-international-fee-calculator</loc></url>
      <url><loc>https://indiecalc.io/privacy-policy</loc></url>
    </urlset>"""
    child_xml_2 = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://indiecalc.io/upwork-freelancer-fee-calculator.html</loc></url>
    </urlset>"""
    robots_txt = "User-agent: *\nSitemap: https://robotsonly.dev/custom-sitemap.xml\n"
    robots_sitemap_xml = """<urlset><url><loc>https://robotsonly.dev/yaml-to-json-validator</loc></url></urlset>"""

    audited_path = tmp_path / "3_audited.json"
    out_path = tmp_path / "3c_sitemap.json"
    cache_dir = tmp_path / "cache"
    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "keyword": "stripe fee calculator",
                        "industry": "fintech_freelance",
                        "top_domains": ["github.com", "indiecalc.io", "robotsonly.dev"],
                        "audit": {"verdict": "BUILD"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_get(url, **kwargs):
        mapping = {
            "https://indiecalc.io/sitemap.xml": (200, sitemap_index_xml),
            "https://indiecalc.io/sitemap-tools.xml": (200, child_xml_1),
            "https://indiecalc.io/sitemap-extra.xml": (200, child_xml_2),
            "https://robotsonly.dev/sitemap.xml": (404, ""),
            "https://robotsonly.dev/robots.txt": (200, robots_txt),
            "https://robotsonly.dev/custom-sitemap.xml": (200, robots_sitemap_xml),
        }
        status, text = mapping[url]
        return SimpleNamespace(status_code=status, text=text)

    mock_session = MagicMock()
    mock_session.get.side_effect = fake_get

    res = run_sitemap_miner(
        input_path=audited_path,
        output_path=out_path,
        cache_dir=cache_dir,
        session=mock_session,
        delay_sec=0.0,
    )

    assert res["domains_checked"] == 2
    assert res["domains_skipped_blocklist"] == 1
    assert res["total_keywords"] == 3
    kws = {k["keyword"] for k in res["keywords"]}
    assert kws == {
        "stripe international fee calculator",
        "upwork freelancer fee calculator",
        "yaml to json validator",
    }

    # Re-run must be 100% cache hit.
    mock_session.get.reset_mock()
    res_cached = run_sitemap_miner(
        input_path=audited_path,
        output_path=out_path,
        cache_dir=cache_dir,
        session=mock_session,
        delay_sec=0.0,
    )
    assert res_cached["network_calls"] == 0
    mock_session.get.assert_not_called()


def test_cli_multi_industry_and_wave2_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    monkeypatch.setattr(config, "RAW_KEYWORDS_PATH", tmp_path / "data" / "1_raw_keywords.json")
    monkeypatch.setattr(config, "TREND_FILTERED_PATH", tmp_path / "data" / "2_trend_filtered.json")
    monkeypatch.setattr(config, "AUDITED_OPPORTUNITIES_PATH", tmp_path / "data" / "3_audited_opportunities.json")
    monkeypatch.setattr(config, "WAVE2_RELATED_KEYWORDS_PATH", tmp_path / "data" / "3b_wave2_related_keywords.json")
    monkeypatch.setattr(config, "SITEMAP_KEYWORDS_PATH", tmp_path / "data" / "3c_sitemap_keywords.json")

    with (
        patch("requests.Session.get", side_effect=AssertionError("No GET in dry-run")),
        patch("requests.Session.post", side_effect=AssertionError("No POST in dry-run")),
    ):
        report = cli.run_dry_run(["1", "2", "3", "3b", "4"], industry="all")
    assert len(report["industries"]) == 9
    assert report["stages"]["step1"]["total_queries"] == 9 * 8 * 7
    assert report["stages"]["step3"]["max_estimated_serper_credits"] == 225

    # Verify Wave 2 deduplication excludes already-audited keywords.
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    config.AUDITED_OPPORTUNITIES_PATH.write_text(
        json.dumps({"opportunities": [{"keyword": "existing tool"}]}),
        encoding="utf-8",
    )
    config.WAVE2_RELATED_KEYWORDS_PATH.write_text(
        json.dumps(
            {
                "keywords": [
                    {"keyword": "existing tool", "industry": "dev_ai", "parent_keyword": "jwt", "source": "serper_related"},
                    {"keyword": "jwt secret generator", "industry": "dev_ai", "parent_keyword": "jwt", "source": "serper_related"},
                ]
            }
        ),
        encoding="utf-8",
    )
    config.SITEMAP_KEYWORDS_PATH.write_text(
        json.dumps(
            {
                "keywords": [
                    {"keyword": "jwt secret generator", "industry": "dev_ai", "source_domain": "jwt.io"},
                    {"keyword": "dmarc record visualizer", "industry": "infra_dns", "source_domain": "dmarc.dev"},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = cli.load_wave2_candidates(
        related_path=config.WAVE2_RELATED_KEYWORDS_PATH,
        sitemap_path=config.SITEMAP_KEYWORDS_PATH,
        audited_path=config.AUDITED_OPPORTUNITIES_PATH,
        raw_path=config.RAW_KEYWORDS_PATH,
    )
    assert [x["keyword"] for x in loaded] == ["jwt secret generator", "dmarc record visualizer"]

