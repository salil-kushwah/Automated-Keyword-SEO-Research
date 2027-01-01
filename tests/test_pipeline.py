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
from pipeline.step1_harvest import get_cached_autocomplete, parse_autocomplete_xml, run_harvest
from pipeline.step2_trends import (
    analyze_interest_series,
    chunk_keywords,
    compute_normalized_interest,
    run_trends_filter,
)
from pipeline.step3_serp_audit import (
    SERP_AUDIT_PROMPT_VERSION,
    SerpAuditResult,
    SerpResultClassification,
    audit_serp_with_gemini,
    compute_competition_score,
    extract_serp_summary,
    get_cached_serp,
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
    BLUEPRINT_PROMPT_VERSION,
    BlueprintToolPlan,
    BlueprintValidationError,
    NicheCluster,
    SiteBlueprint,
    build_blueprint_prompt,
    compute_composite_score,
    generate_site_blueprint,
    merge_duplicate_opportunities,
    rank_opportunities_dataframe,
    run_cluster_and_export,
    validate_blueprint_tools,
)
from utils.cache import DiskCache
from utils.filters import canonicalize_for_dedup, has_stale_year, is_skipped_domain, matches_blocklist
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
    monkeypatch.setattr(config, "GKP_IMPORTED_PATH", data_dir / "gkp_keywords.json")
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


def _make_v3_audit(
    keyword: str,
    *,
    verdict: str = "BUILD",
    has_clear_tool_intent: bool = True,
    is_navigational: bool = False,
    google_widget_blocks_clicks: bool = False,
    answered_by_one_line_fact: bool = False,
    categories: list[str] | None = None,
    execution_type: str = "Client-Side",
) -> SerpAuditResult:
    cats = categories or (["forum", "article", "other"] if verdict == "BUILD" else ["big_site_tool", "official_page"])
    classifications = [
        SerpResultClassification(position=i + 1, domain=f"site{i + 1}.com", category=cat)
        for i, cat in enumerate(cats)
    ]
    return SerpAuditResult(
        keyword=keyword,
        has_clear_tool_intent=has_clear_tool_intent,
        is_navigational=is_navigational,
        google_widget_blocks_clicks=google_widget_blocks_clicks,
        answered_by_one_line_fact=answered_by_one_line_fact,
        result_classifications=classifications,
        weakness_reasons=["Reddit thread in top 5"] if verdict == "BUILD" else ["Dedicated tools rank"],
        execution_type=execution_type,
        verdict=verdict,
    )


def test_analyze_interest_series_trends() -> None:
    # 52w vs 52w (>=20% threshold, >=26 non-zero weeks out of 104)
    growing = analyze_interest_series([10] * 52 + [20] * 52)
    stable = analyze_interest_series([40] * 52 + [42] * 52)  # +5% -> stable
    declining = analyze_interest_series([60] * 52 + [30] * 52)  # -50% -> declining
    sparse = analyze_interest_series([0] * 90 + [50] * 14)      # <26 non-zero -> unknown
    short = analyze_interest_series([10, 20, 30, 40])           # <104 weeks -> unknown
    dead = analyze_interest_series([0] * 104)
    legacy_with_partial = analyze_interest_series([10] * 157 + [20] * 52 + [20] * 52 + [0], complete_weeks_only=False)

    assert growing["trend_slope"] == "growing"
    assert growing["avg_interest"] == 15.0
    assert stable["trend_slope"] == "stable"
    assert declining["trend_slope"] == "declining"
    assert sparse["trend_slope"] == "unknown"
    assert short["trend_slope"] == "unknown"
    assert dead["avg_interest"] == 0.0
    assert dead["trend_slope"] == "unknown"
    assert legacy_with_partial["trend_slope"] == "stable"


def test_chunk_keywords_batches_of_four() -> None:
    items = [{"keyword": f"kw-{i}"} for i in range(10)]
    batches = chunk_keywords(items)
    assert config.TRENDS_BATCH_SIZE == 4
    assert [len(b) for b in batches] == [4, 4, 2]


def test_compute_normalized_interest_benchmark_scaling() -> None:
    assert compute_normalized_interest(25.0, 50.0) == 25.0
    assert compute_normalized_interest(50.0, 50.0) == 50.0
    assert compute_normalized_interest(120.0, 20.0) == 300.0  # uncapped (Item 4)
    assert compute_normalized_interest(14.5, 0.0) is None     # unknown on zero benchmark (Item 5)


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

    # 105 weeks (104 complete + 1 partial) so 52w vs 52w evaluates cleanly.
    dates = pd.date_range("2024-01-01", periods=105, freq="W")
    df_batch_1 = pd.DataFrame(
        {
            "json formatter offline": [20] * 52 + [40] * 52 + [99],
            "dead zero tool": [0] * 105,
            "regex tester live": [50] * 105,
            "ssl expiry checker": [30] * 52 + [15] * 52 + [0],
            "regex tester": [20] * 105,
            "isPartial": [False] * 104 + [True],
        },
        index=dates,
    )
    df_batch_2 = pd.DataFrame(
        {
            "dns propagation bulk": [15] * 52 + [20] * 52,
            "stripe fee calculator": [35] * 52 + [60] * 52,
            "regex tester": [20] * 104,
            "isPartial": [False] * 104,
        },
        index=dates[:104],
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
    first_kw_list = mock_client.build_payload.call_args_list[0].kwargs["kw_list"]
    assert config.DEFAULT_TRENDS_BENCHMARK in first_kw_list
    assert len(first_kw_list) == 5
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
    # stripe avg = 47.5, benchmark avg = 20.0 -> uncapped round((47.5/20.0)*50, 2) = 118.75
    assert stripe_rec["avg_interest"] == 47.5
    assert stripe_rec["normalized_interest"] == 118.75
    assert stripe_rec["trend_slope"] == "growing"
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

    dates = pd.date_range("2024-01-01", periods=104, freq="W")
    df_pass_1 = pd.DataFrame(
        {
            "pdf converter": [80] * 52 + [100] * 52,
            "stripe fee calculator": [0] * 104,
            "bulk ssl expiry checker": [0] * 104,
            "regex tester": [10] * 104,
            "isPartial": [False] * 104,
        },
        index=dates,
    )
    df_rescue = pd.DataFrame(
        {
            "stripe fee calculator": [20] * 52 + [50] * 52,
            "bulk ssl expiry checker": [10] * 52 + [25] * 52,
            "regex tester": [20] * 104,
            "isPartial": [False] * 104,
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


def test_extract_serp_summary_extracts_top10_and_widgets() -> None:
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
            for i in range(1, 13)
        ],
    }
    summary = extract_serp_summary(raw)
    assert summary["has_answer_box"] is True
    assert summary["has_knowledge_graph"] is True
    assert len(summary["organic_results"]) == 10
    assert summary["organic_results"][0]["domain"] == "example1.com"
    assert len(extract_serp_summary(raw, max_results=5)["organic_results"]) == 5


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
        kw = contents.split("Target keyword: ")[1].splitlines()[0].strip()
        audit = _make_v3_audit(kw, verdict="BUILD")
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
    assert res1["candidate_count"] == 2
    assert res1["build_count"] == 0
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


def test_step3_prompt_v4_and_tool_intent_guardrail(tmp_path: Path) -> None:
    from pipeline.step3_serp_audit import SerpAIClassification, build_serp_audit_prompt

    assert SERP_AUDIT_PROMPT_VERSION == "v6"
    assert "verdict" not in SerpAIClassification.model_fields
    prompt = build_serp_audit_prompt("dummy target query", {"organic_results": []})
    assert "Do NOT decide BUILD/SKIP" in prompt
    assert "has_clear_tool_intent=false" in prompt
    assert "is_navigational=true" in prompt
    assert "answered_by_one_line_fact=true" in prompt
    assert "big_site_tool" in prompt
    assert "small_site_tool" in prompt
    # Item 11: No test keywords leaked into prompt instructions.
    for leaked in (
        "cargo planner",
        "wise price calculator",
        "rent vs buy calculator nyt",
        "stripe fee calculator",
        "paypal fee check",
        "fiverr fees",
        "freelance hourly rate",
        "ssl tax rate",
        "binomial pdf",
        "how much is a board foot",
    ):
        assert leaked not in prompt.lower()

    # Even if a mocked LLM returns verdict="BUILD" with has_clear_tool_intent=False, Python computes SKIP.
    inconsistent_audit = _make_v3_audit(
        "ssl tax rate", verdict="BUILD", has_clear_tool_intent=False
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
    expected = _make_v3_audit("jwt decoder", verdict="BUILD")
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
    expected = _make_v3_audit("jwt decoder", verdict="BUILD")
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
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "widget blocked calc",
            "industry": "dev_ai",
            "normalized_interest": 80.0,
            "cross_industry_interest": 80.0,
            "avg_interest": 80.0,
            "peak_interest": 100.0,
            "trend_slope": "stable",
            "trend_slope_value": 0.01,
            "has_answer_box": True,
            "has_knowledge_graph": False,
            "top_domains": ["google.com"],
            "seed": "calc",
            "modifier": "calculator",
            "audit": _make_v3_audit("widget blocked calc", verdict="SKIP", google_widget_blocks_clicks=True).model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "stripe fee calculator",
            "industry": "fintech_freelance",
            "monthly_searches": 2400,
            "cpc": 2.5,
            "normalized_interest": 50.0,
            "cross_industry_interest": 50.0,
            "avg_interest": 50.0,
            "peak_interest": 65.0,
            "trend_slope": "growing",
            "trend_slope_value": 0.25,
            "has_answer_box": False,
            "has_knowledge_graph": False,
            "top_domains": ["reddit.com", "blog.example.com"],
            "seed": "stripe fee",
            "modifier": "calculator",
            "audit": _make_v3_audit("stripe fee calculator", verdict="BUILD", categories=["forum", "article", "article"]).model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "bulk dns checker",
            "industry": "infra_dns",
            "monthly_searches": 1200,
            "cpc": 1.8,
            "normalized_interest": 30.0,
            "cross_industry_interest": 30.0,
            "avg_interest": 30.0,
            "peak_interest": 40.0,
            "trend_slope": "stable",
            "trend_slope_value": 0.02,
            "has_answer_box": False,
            "has_knowledge_graph": False,
            "top_domains": ["forum.example.org"],
            "seed": "dns",
            "modifier": "bulk",
            "audit": _make_v3_audit("bulk dns checker", verdict="BUILD", categories=["article", "other"], execution_type="Oracle-Backend").model_dump(),
        },
    ]
    audited_path.write_text(json.dumps({"opportunities": opportunities}), encoding="utf-8")

    blueprint = SiteBlueprint(
        executive_summary="Focus first on client-side fintech calculators with weak SERPs.",
        top_recommended_hub="Creator & SaaS Fee Calculators",
        clusters=[
            NicheCluster(
                niche_name="Creator & SaaS Fee Calculators",
                site_concept="Ad-supported static calculators for SaaS founders.",
                target_audience="Indie hackers and e-commerce sellers",
                primary_rpm_tier="High",
                monetization_strategy="Display ads & B2B fintech affiliate links",
                shared_architecture="Static pre-rendered HTML per tool on Cloudflare Pages",
                internal_linking_strategy="Cross-link Stripe and DNS tools via hub pages",
                tools=[
                    BlueprintToolPlan(
                        keyword="stripe fee calculator",
                        tool_name="Stripe Fee Calculator",
                        url_slug="/stripe-fee-calculator",
                        page_title="Stripe Fee Calculator",
                        execution_type="Client-Side",
                        mvp_scope="Instant fee + reverse pass-through calculator",
                        differentiator="Outperforms forum and blog results in SERP",
                    ),
                    BlueprintToolPlan(
                        keyword="bulk dns checker",
                        tool_name="Bulk DNS Checker",
                        url_slug="/bulk-dns-checker",
                        page_title="Bulk DNS Checker",
                        execution_type="Oracle-Backend",
                        mvp_scope="Parallel DNS lookup utility",
                        differentiator="Cleaner standalone tool vs forum threads",
                    ),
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
    assert res["top_blueprint_count"] == 2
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
    assert "cross_industry_interest" in df.columns
    assert "competition_score" in df.columns

    prompt_arg = mock_genai.models.generate_content.call_args.kwargs["contents"]
    assert "stripe fee calculator" in prompt_arg
    assert "bulk dns checker" in prompt_arg
    assert "widget blocked calc" not in prompt_arg

    md_text = md_path.read_text(encoding="utf-8")
    assert "Creator & SaaS Fee Calculators" in md_text
    assert "`stripe fee calculator`" in md_text
    assert "widget blocked calc" not in md_text
    assert "measured Google Keyword Planner CPC" in md_text


def test_step4_empty_build_df_and_rebalanced_weights(tmp_path: Path) -> None:
    assert config.COMPETITION_MAX_POINTS == 45.0
    assert config.DEMAND_MAX_POINTS == 45.0
    assert config.VALUE_MAX_POINTS == 5.0
    assert config.MIN_BUILD_INTEREST == 5.0
    assert config.SERPER_NUM_RESULTS == 10
    assert config.MAX_SERP_CANDIDATES_PER_INDUSTRY == 25
    assert config.TOP_BLUEPRINT_COUNT == 30
    assert len(config.INDUSTRY_CONFIGS) == 9
    assert config.INDUSTRY_CONFIGS["fintech_freelance"]["benchmark"] == "paypal fee calculator"
    assert config.INDUSTRY_CONFIGS["ecommerce_shipping"]["benchmark"] == "paypal fee calculator"
    assert config.INDUSTRY_CONFIGS["audio_video"]["benchmark"] == "paypal fee calculator"

    # Without real CPC, value points = 0 (0.8*45 + 1.0*45 + 5 + 0 = 86.0); with $5.00 CPC -> 91.0
    score_no_cpc = compute_composite_score(
        {
            "competition_score": 8.0,
            "cross_industry_interest": 1000.0,
            "normalized_interest": 1000.0,
            "trend_slope": "growing",
            "estimated_rpm_tier": "assumed",
            "verdict": "BUILD",
        },
        build_demands=[25.0, 200.0, 1000.0],
    )
    assert score_no_cpc == 86.0

    score_with_cpc = compute_composite_score(
        {
            "competition_score": 8.0,
            "cross_industry_interest": 1000.0,
            "normalized_interest": 1000.0,
            "trend_slope": "growing",
            "cpc": 5.0,
            "verdict": "BUILD",
        },
        build_demands=[25.0, 200.0, 1000.0],
    )
    assert score_with_cpc == 91.0

    audited_path = tmp_path / "3_audited_opportunities.json"
    csv_path = tmp_path / "output" / "winning_tools.csv"
    md_path = tmp_path / "output" / "site_blueprint.md"
    cache_dir = tmp_path / "cache"

    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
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
    assert matches_blocklist("dmarc review online") is True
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

    dates = pd.date_range("2024-01-01", periods=104, freq="W")
    df_anchor = pd.DataFrame(
        {
            "paypal fee calculator": [20] * 104,
            "regex tester": [40] * 104,
            "isPartial": [False] * 104,
        },
        index=dates,
    )
    df_dev = pd.DataFrame(
        {
            "jwt generator": [20] * 104,
            "regex tester": [40] * 104,
            "isPartial": [False] * 104,
        },
        index=dates,
    )
    df_fin = pd.DataFrame(
        {
            "paypal fee check": [15] * 104,
            "paypal fee calculator": [30] * 104,
            "isPartial": [False] * 104,
        },
        index=dates,
    )

    mock_client = MagicMock()
    mock_client.interest_over_time.side_effect = [df_anchor, df_dev, df_fin]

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
    assert ["paypal fee check", "paypal fee calculator"] in kw_lists
    # Within-industry normalized_interest == 25.0 each; fintech benchmark is 0.5x anchor -> cross=12.5
    jwt_rec = next(c for c in res["candidates"] if c["keyword"] == "jwt generator")
    paypal_rec = next(c for c in res["candidates"] if c["keyword"] == "paypal fee check")
    assert jwt_rec["normalized_interest"] == 25.0
    assert jwt_rec["cross_industry_interest"] == 25.0
    assert paypal_rec["normalized_interest"] == 25.0
    assert paypal_rec["cross_industry_interest"] == 12.5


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
        audit = _make_v3_audit(kw, verdict=verdict, has_clear_tool_intent=(verdict == "BUILD"))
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
    assert res["candidate_count"] == 1
    assert res["build_count"] == 0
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


def test_single_industry_preserves_other_industries_across_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 1: Single-industry runs across Steps 1, 2, 3, 3b, 4 must preserve other industries."""
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    out_dir = tmp_path / "output"
    raw_path = data_dir / "1_raw_keywords.json"
    trends_path = data_dir / "2_trend_filtered.json"
    audited_path = data_dir / "3_audited_opportunities.json"
    wave2_path = data_dir / "3b_wave2_related_keywords.json"
    sitemap_path = data_dir / "3c_sitemap_keywords.json"
    csv_path = out_dir / "winning_tools.csv"
    md_path = out_dir / "site_blueprint.md"

    # Pre-seed dev_ai records across Stage 1, 2, 3, 3b, 3c files.
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps(
            {
                "keywords": [
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "jwt decoder online", "industry": "dev_ai", "seed": "jwt", "modifier": "online"},
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "old infra tool", "industry": "infra_dns", "seed": "dmarc", "modifier": "checker"},
                ]
            }
        ),
        encoding="utf-8",
    )
    trends_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "jwt decoder online",
                        "industry": "dev_ai",
                        "normalized_interest": 60.0,
                        "cross_industry_interest": 60.0,
                        "avg_interest": 30.0,
                        "trend_slope": "stable",
                    },
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "old infra tool",
                        "industry": "infra_dns",
                        "normalized_interest": 35.0,
                        "cross_industry_interest": 35.0,
                        "avg_interest": 17.5,
                        "trend_slope": "stable",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "jwt decoder online",
                        "industry": "dev_ai",
                        "normalized_interest": 60.0,
                        "cross_industry_interest": 60.0,
                        "avg_interest": 30.0,
                        "trend_slope": "stable",
                        "top_domains": ["jwtforum.example"],
                        "top_urls": ["https://jwtforum.example/thread/1"],
                        "audit": {
                            "keyword": "jwt decoder online",
                            "has_clear_tool_intent": True,
                            "is_navigational": False,
                            "google_widget_blocks_clicks": False,
                            "answered_by_one_line_fact": False,
                            "result_classifications": [{"position": 1, "domain": "jwtforum.example", "category": "forum"}],
                            "weakness_reasons": ["Forum thread #1"],
                            "execution_type": "Client-Side",
                            "verdict": "BUILD",
                            "competition_score": 10.0,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    wave2_path.write_text(
        json.dumps(
            {
                "keywords": [
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "jwt payload viewer", "industry": "dev_ai", "parent_keyword": "jwt decoder online", "source": "serper_related"}
                ]
            }
        ),
        encoding="utf-8",
    )
    sitemap_path.write_text(
        json.dumps(
            {
                "keywords": [
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "jwt header inspector", "industry": "dev_ai", "source_domain": "jwtforum.example"}
                ]
            }
        ),
        encoding="utf-8",
    )

    # Step 1 for infra_dns only (1 seed x 1 modifier).
    monkeypatch.setattr(
        config,
        "INDUSTRY_CONFIGS",
        {
            "dev_ai": {"benchmark": "regex tester", "rpm_tier": "High", "seeds": ["jwt"]},
            "infra_dns": {"benchmark": "regex tester", "rpm_tier": "High", "seeds": ["dmarc"]},
        },
    )
    monkeypatch.setattr(config, "INTENT_MODIFIERS", ["checker"])
    ac_xml = '<toplevel><CompleteSuggestion><suggestion data="dmarc record checker"/></CompleteSuggestion></toplevel>'
    ac_resp = MagicMock()
    ac_resp.text = ac_xml
    ac_resp.raise_for_status = MagicMock()
    mock_session = MagicMock()
    mock_session.get.return_value = ac_resp

    run_harvest(
        output_path=raw_path,
        cache_dir=cache_dir,
        industry="infra_dns",
        session=mock_session,
        delay_sec=0.0,
    )
    raw_kws = {r["keyword"]: r["industry"] for r in json.loads(raw_path.read_text(encoding="utf-8"))["keywords"]}
    assert raw_kws == {"jwt decoder online": "dev_ai", "dmarc record checker": "infra_dns"}

    # Step 2 for infra_dns only using custom TrendsProvider.
    class _FixedProvider:
        def fetch_interest_over_time(self, keywords, timeframe, geo):
            return ({kw: [20.0] * 105 for kw in keywords}, False)

    run_trends_filter(
        input_path=raw_path,
        output_path=trends_path,
        cache_dir=cache_dir,
        industry="infra_dns",
        trends_provider=_FixedProvider(),
        delay_sec=0.0,
    )
    trend_kws = {c["keyword"]: c["industry"] for c in json.loads(trends_path.read_text(encoding="utf-8"))["candidates"]}
    assert trend_kws == {"jwt decoder online": "dev_ai", "dmarc record checker": "infra_dns"}

    # Step 3 for infra_dns only (mock Serper + mock Gemini).
    serp_payload = {
        "organic": [{"position": 1, "title": "DMARC guide", "link": "https://dnsblog.example/dmarc", "snippet": "Blog"}],
        "relatedSearches": [{"query": "dmarc tag validator"}],
        "peopleAlsoAsk": [],
    }
    serp_resp = MagicMock()
    serp_resp.json.return_value = serp_payload
    serp_resp.raise_for_status = MagicMock()
    mock_session.post.return_value = serp_resp

    audit_obj = SerpAuditResult(
        keyword="dmarc record checker",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        result_classifications=[SerpResultClassification(position=1, domain="dnsblog.example", category="article")],
        weakness_reasons=["Top result is a blog post"],
        execution_type="Oracle-Backend",
        verdict="BUILD",
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=audit_obj, text=""),
    ]
    run_serp_audit(
        input_path=trends_path,
        output_path=audited_path,
        wave2_output_path=wave2_path,
        cache_dir=cache_dir,
        industry="infra_dns",
        serper_api_key="test-serper",
        gemini_api_key="test-gemini",
        session=mock_session,
        genai_client_factory=lambda _k: fake_client,
        gemini_delay_sec=0.0,
    )
    audited_kws = {o["keyword"]: o["industry"] for o in json.loads(audited_path.read_text(encoding="utf-8"))["opportunities"]}
    assert audited_kws == {"jwt decoder online": "dev_ai", "dmarc record checker": "infra_dns"}
    w2_kws = {k["keyword"]: k["industry"] for k in json.loads(wave2_path.read_text(encoding="utf-8"))["keywords"]}
    assert w2_kws == {"jwt payload viewer": "dev_ai", "dmarc tag validator": "infra_dns"}

    # Step 3b for infra_dns only.
    robots_resp = MagicMock(status_code=404, text="")
    sm_resp = MagicMock(
        status_code=200,
        text='<urlset><url><loc>https://dnsblog.example/spf-syntax-checker</loc></url></urlset>',
    )
    sm_resp.raise_for_status = MagicMock()
    sm_session = MagicMock()
    sm_session.get.side_effect = [sm_resp, robots_resp]
    run_sitemap_miner(
        input_path=audited_path,
        output_path=sitemap_path,
        cache_dir=cache_dir,
        industry="infra_dns",
        session=sm_session,
        delay_sec=0.0,
    )
    sm_kws = {k["keyword"]: k["industry"] for k in json.loads(sitemap_path.read_text(encoding="utf-8"))["keywords"]}
    assert sm_kws == {"jwt header inspector": "dev_ai", "spf syntax checker": "infra_dns"}

    # Step 4 with industry="infra_dns" generates an infra_dns blueprint while STILL keeping dev_ai in winning_tools.csv.
    bp = SiteBlueprint(
        executive_summary="DNS hub.",
        top_recommended_hub="DNS Hub",
        clusters=[
            NicheCluster(
                niche_name="DNS Utilities",
                site_concept="Static tool hub",
                target_audience="Sysadmins",
                primary_rpm_tier="High",
                monetization_strategy="Display ads",
                shared_architecture="Static HTML per tool",
                internal_linking_strategy="Cross links",
                tools=[
                    BlueprintToolPlan(
                        keyword="dmarc record checker",
                        tool_name="DMARC Checker",
                        url_slug="/dmarc-checker",
                        page_title="DMARC Checker",
                        execution_type="Oracle-Backend",
                        mvp_scope="Check DMARC",
                        differentiator="Top result is a blog post",
                    ),
                ],
            )
        ],
        recommended_build_order=["dmarc record checker"],
    )
    bp_client = MagicMock()
    bp_client.models.generate_content.return_value = SimpleNamespace(parsed=bp, text="")
    run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        cache_dir=cache_dir,
        industry="infra_dns",
        gemini_api_key="test-gemini",
        genai_client_factory=lambda _k: bp_client,
        gkp_data={"dmarc record checker": {"monthly_searches": 800, "cpc": 2.5}},
    )
    exported = pd.read_csv(csv_path)
    assert set(exported["keyword"].tolist()) == {"jwt decoder online", "dmarc record checker"}


def test_locale_cache_keys_and_legacy_us_fallback(tmp_path: Path) -> None:
    """Fix 2 & Fix 12: Locale-aware Autocomplete & Serper cache keys keep legacy US readable."""
    ac_cache = DiskCache(tmp_path / "cache", namespace="autocomplete")
    ac_cache.set("json parser", '<toplevel><CompleteSuggestion><suggestion data="json parser online"/></CompleteSuggestion></toplevel>')
    assert get_cached_autocomplete("json parser", ac_cache, gl="us", hl="en") == ["json parser online"]
    assert get_cached_autocomplete("json parser", ac_cache, gl="gb", hl="en") is None

    serp_cache = DiskCache(tmp_path / "cache", namespace="serper")
    legacy_payload_5 = {"organic": [{"position": i, "link": f"https://a.example/{i}"} for i in range(1, 6)]}
    serp_cache.set("regex tool", legacy_payload_5, metadata={"gl": "us", "num": 5})
    # Legacy num=5 US cache is reused for num_results=10 too (never reused across countries).
    assert get_cached_serp("regex tool", serp_cache, gl="us", num_results=5) == legacy_payload_5
    assert get_cached_serp("regex tool", serp_cache, gl="us", num_results=10) == legacy_payload_5
    assert get_cached_serp("regex tool", serp_cache, gl="ca", num_results=5) is None
    assert get_cached_serp("regex tool", serp_cache, gl="ca", num_results=10) is None


def test_low_demand_stale_year_and_industry_rpm_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixes 3, 6, 8, 9-yr, 10, 16: cross-industry MIN_BUILD_INTEREST, UNKNOWN_DEMAND, injectable year, RPM tier."""
    import utils.filters as filters_mod

    injected_year = 2030
    monkeypatch.setattr(filters_mod, "get_current_year", lambda: injected_year)
    # Tax keywords allow previous year (filing season), while older years and non-tax previous years remain stale.
    assert has_stale_year(f"tax calculator {injected_year - 1}") is False
    assert has_stale_year(f"tax calculator {injected_year - 2}") is True
    assert has_stale_year(f"fee calculator {injected_year - 1}") is True
    assert has_stale_year(f"tax calculator {injected_year}") is False
    assert has_stale_year(f"tax calculator {injected_year + 1}") is False
    assert has_stale_year("tax calculator 2026", current_year=2027) is False
    assert has_stale_year("tax calculator 2025", current_year=2027) is True
    assert has_stale_year("tax calculator 2026", current_year=2026) is False
    # Numbers followed by measurement units are not treated as stale years.
    assert has_stale_year("2000 watt solar generator", current_year=2027) is False
    assert has_stale_year("2000-watt inverter calculator", current_year=2027) is False
    assert has_stale_year("2048 px image converter", current_year=2027) is False
    assert has_stale_year("2000 watt solar generator 2024", current_year=2027) is True
    assert has_stale_year("2024 w-2 tax calculator", current_year=2027) is True

    audited_path = tmp_path / "3_audited.json"
    csv_path = tmp_path / "winning_tools.csv"
    md_path = tmp_path / "site_blueprint.md"

    def _opp(
        kw: str,
        ind: str,
        norm: float | None,
        cross: float | None,
        demand_status: str = "measured",
        extra_audit: dict | None = None,
    ) -> dict:
        audit = {
            "keyword": kw,
            "has_clear_tool_intent": True,
            "is_navigational": False,
            "google_widget_blocks_clicks": False,
            "answered_by_one_line_fact": False,
            "result_classifications": [{"position": 1, "domain": "forum.example", "category": "forum"}],
            "weakness_reasons": ["Forum #1"],
            "execution_type": "Client-Side",
            "estimated_rpm_tier": "Low",  # overridden by industry config for known industries
            "verdict": "BUILD",
            "competition_score": 10.0,
        }
        if extra_audit:
            audit.update(extra_audit)
        return {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": kw,
            "industry": ind,
            "normalized_interest": norm,
            "cross_industry_interest": cross,
            "avg_interest": norm,
            "demand_status": demand_status,
            "trend_slope": "stable",
            "top_domains": [f"{kw.replace(' ', '')}.example"],
            "top_urls": [f"https://{kw.replace(' ', '')}.example/1"],
            "audit": audit,
        }

    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {**_opp("audio bitrate calc", "audio_video", 60.0, 55.0), "monthly_searches": 1500},
                    # In-industry norm is high (80.0), but cross_industry_interest < 5 -> LOW_DEMAND!
                    _opp("weak cross calc", "dev_ai", 80.0, 4.9),
                    # Unmeasured / unreliable anchor -> UNKNOWN_DEMAND (not LOW_DEMAND)!
                    _opp("unmeasured calc", "fintech_freelance", None, None, demand_status="unknown"),
                    _opp(f"quarterly tax calculator {injected_year - 2}", "fintech_freelance", 80.0, 80.0),
                    _opp(f"fee calculator {injected_year - 1}", "fintech_freelance", 80.0, 80.0),
                ]
            }
        ),
        encoding="utf-8",
    )
    bp = SiteBlueprint(
        executive_summary="Only qualified BUILD tool included.",
        top_recommended_hub="Audio Hub",
        clusters=[
            NicheCluster(
                niche_name="Audio Tools",
                site_concept="Static audio utilities",
                target_audience="Podcasters",
                primary_rpm_tier="Low",
                monetization_strategy="Display ads",
                shared_architecture="Static HTML pages",
                internal_linking_strategy="Footer links",
                tools=[
                    BlueprintToolPlan(
                        keyword="audio bitrate calc",
                        tool_name="Audio Bitrate Calculator",
                        url_slug="/audio-bitrate-calc",
                        page_title="Audio Bitrate Calculator",
                        execution_type="Client-Side",
                        mvp_scope="Compute bitrate",
                        differentiator="Forum #1",
                    )
                ],
            )
        ],
        recommended_build_order=["audio bitrate calc"],
    )
    bp_client = MagicMock()
    bp_client.models.generate_content.return_value = SimpleNamespace(parsed=bp, text="")

    run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        cache_dir=tmp_path / "cache",
        gemini_api_key="test-key",
        genai_client_factory=lambda _k: bp_client,
    )

    df = pd.read_csv(csv_path)
    verdicts = dict(zip(df["keyword"], df["verdict"]))
    rpms = dict(zip(df["keyword"], df["estimated_rpm_tier"]))
    assert verdicts["audio bitrate calc"] == "BUILD"
    assert verdicts["weak cross calc"] == "LOW_DEMAND"
    assert verdicts["unmeasured calc"] == "UNKNOWN_DEMAND"
    assert verdicts[f"quarterly tax calculator {injected_year - 2}"] == "SKIP"
    assert verdicts[f"fee calculator {injected_year - 1}"] == "SKIP"
    # Without real CPC, estimated_rpm_tier must be marked "assumed" (never fake High/Low per industry).
    assert rpms["audio bitrate calc"] == "assumed"
    assert rpms["weak cross calc"] == "assumed"

    md_text = md_path.read_text(encoding="utf-8")
    assert "audio bitrate calc" in md_text
    assert "weak cross calc" not in md_text
    assert "unmeasured calc" not in md_text
    assert "assumed" in md_text
    assert "not measured traffic or backlink difficulty" in md_text


def test_zero_benchmark_requery_unknown_and_anchor_scaling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixes 4, 5, 6: Uncapped >100 interest, zero-benchmark pair re-query -> unknown fallback, anchor scaling."""
    monkeypatch.setattr(
        config,
        "INDUSTRY_CONFIGS",
        {
            "fintech_freelance": {"benchmark": "stripe fee calculator", "rpm_tier": "High", "seeds": ["upwork"]},
        },
    )
    raw_path = tmp_path / "1_raw.json"
    out_path = tmp_path / "2_trends.json"
    raw_path.write_text(
        json.dumps(
            {
                "keywords": [
                    {"keyword": "mega popular calc", "industry": "fintech_freelance"},
                    {"keyword": "orphaned query", "industry": "fintech_freelance"},
                    {"keyword": "truly unknown pair", "industry": "fintech_freelance"},
                ]
            }
        ),
        encoding="utf-8",
    )

    calls: list[list[str]] = []

    class _AnchorAndZeroBenchProvider:
        def fetch_interest_over_time(self, keywords, timeframe, geo):
            calls.append(list(keywords))
            kw_set = set(keywords)
            # 1) Anchor call: ["stripe fee calculator", "regex tester"] -> stripe benchmark is 2x anchor (100 vs 50).
            if kw_set == {"stripe fee calculator", "regex tester"}:
                return ({"stripe fee calculator": [100.0] * 105, "regex tester": [50.0] * 105}, False)
            # 2) Initial 3-keyword batch: benchmark averages 0 while mega & truly unknown > 0.
            if "mega popular calc" in kw_set and "truly unknown pair" in kw_set:
                return (
                    {
                        "mega popular calc": [50.0] * 105,
                        "orphaned query": [0.0] * 105,
                        "truly unknown pair": [40.0] * 105,
                        "stripe fee calculator": [0.0] * 105,
                    },
                    False,
                )
            # 3) Pair re-query for "mega popular calc": benchmark recovers (avg 10 vs 50 -> norm 250.0, uncapped!).
            if kw_set == {"mega popular calc", "stripe fee calculator"}:
                return (
                    {"mega popular calc": [50.0] * 105, "stripe fee calculator": [10.0] * 105},
                    False,
                )
            # 4) Pair re-query for "truly unknown pair": benchmark still 0, and bridge attempts also fail -> must become None ("unknown").
            if kw_set == {"truly unknown pair", "stripe fee calculator"}:
                return (
                    {"truly unknown pair": [40.0] * 105, "stripe fee calculator": [0.0] * 105},
                    False,
                )
            if "truly unknown pair" in kw_set and len(kw_set) == 2:
                other = (kw_set - {"truly unknown pair"}).pop()
                return ({"truly unknown pair": [40.0] * 105, other: [0.0] * 105}, False)
            if "regex tester" in kw_set and len(kw_set) == 2:
                other = (kw_set - {"regex tester"}).pop()
                return ({other: [0.0] * 105, "regex tester": [50.0] * 105}, False)
            raise AssertionError(f"Unexpected Trends query: {keywords}")

    res = run_trends_filter(
        input_path=raw_path,
        output_path=out_path,
        cache_dir=tmp_path / "cache",
        industry="fintech_freelance",
        trends_provider=_AnchorAndZeroBenchProvider(),
        delay_sec=0.0,
    )
    by_kw = {c["keyword"]: c for c in res["candidates"]}
    assert by_kw["mega popular calc"]["normalized_interest"] == pytest.approx(250.0)
    # Benchmark is 2.0x global anchor ("regex tester"), so cross_industry_interest == 250 * 2.0 == 500.0.
    assert by_kw["mega popular calc"]["cross_industry_interest"] == pytest.approx(500.0)
    assert by_kw["truly unknown pair"]["normalized_interest"] is None
    assert by_kw["truly unknown pair"]["demand_status"] == "unknown"
    assert "orphaned query" not in by_kw
    assert sum(1 for c in calls if "orphaned query" in c) == 1
    assert ["truly unknown pair", "regex tester"] in calls


def test_step2_tiny_benchmark_retries_solo_then_bridge_then_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 1: Tiny benchmark (<10.0) like 0.06 triggers solo retry, then bridge term, else UNKNOWN_DEMAND."""
    monkeypatch.setattr(
        config,
        "INDUSTRY_CONFIGS",
        {
            "fintech_freelance": {"benchmark": "stripe fee calculator", "rpm_tier": "High", "seeds": ["fee"]},
        },
    )
    raw_path = tmp_path / "1_raw.json"
    out_path = tmp_path / "2_trends.json"
    raw_path.write_text(
        json.dumps(
            {
                "keywords": [
                    {"keyword": "solo recovers calc", "industry": "fintech_freelance"},
                    {"keyword": "bridge recovers calc", "industry": "fintech_freelance"},
                    {"keyword": "unmeasurable calc", "industry": "fintech_freelance"},
                ]
            }
        ),
        encoding="utf-8",
    )

    class _TinyBenchmarkProvider:
        def fetch_interest_over_time(self, keywords, timeframe, geo):
            s = set(keywords)
            # Anchor scaling: stripe vs regex -> 1.5x (0.5 vs 60 is <10, so bridge via paypal fee calculator)
            if s == {"stripe fee calculator", "regex tester"}:
                return ({"stripe fee calculator": [0.5] * 105, "regex tester": [60.0] * 105}, False)
            if s == {"paypal fee calculator", "regex tester"}:
                return ({"paypal fee calculator": [20.0] * 105, "regex tester": [40.0] * 105}, False)
            if s == {"stripe fee calculator", "paypal fee calculator"}:
                return ({"stripe fee calculator": [10.0] * 105, "paypal fee calculator": [20.0] * 105}, False)
            # Initial batch: benchmark is 0.06 (not 0!), which must NOT be accepted!
            if {"solo recovers calc", "bridge recovers calc", "unmeasurable calc"} <= s:
                return (
                    {
                        "solo recovers calc": [30.0] * 105,
                        "bridge recovers calc": [24.0] * 105,
                        "unmeasurable calc": [12.0] * 105,
                        "stripe fee calculator": [0.06] * 105,
                    },
                    False,
                )
            # Solo retry 1: benchmark recovers >= 10 -> 15 vs 30 => norm=100, cross=100 * 0.25 = 25.0
            if s == {"solo recovers calc", "stripe fee calculator"}:
                return (
                    {"solo recovers calc": [30.0] * 105, "stripe fee calculator": [15.0] * 105},
                    False,
                )
            # Solo retry 2: benchmark stays tiny (0.06 < 10) -> must fall through to bridge!
            if s == {"bridge recovers calc", "stripe fee calculator"}:
                return (
                    {"bridge recovers calc": [40.0] * 105, "stripe fee calculator": [0.06] * 105},
                    False,
                )
            # Bridge check against regex tester: regex avg is 0.06 (<10), so fall through to paypal fee calculator
            if s == {"bridge recovers calc", "regex tester"}:
                return (
                    {"bridge recovers calc": [50.0] * 105, "regex tester": [0.06] * 105},
                    False,
                )
            if s == {"bridge recovers calc", "paypal fee calculator"}:
                return (
                    {"bridge recovers calc": [12.0] * 105, "paypal fee calculator": [24.0] * 105},
                    False,
                )
            # Solo + bridges for unmeasurable calc all fail (<10) -> UNKNOWN_DEMAND
            if "unmeasurable calc" in s and len(s) == 2:
                other = (s - {"unmeasurable calc"}).pop()
                return ({"unmeasurable calc": [10.0] * 105, other: [0.06] * 105}, False)
            raise AssertionError(f"Unexpected Trends query: {keywords}")

    res = run_trends_filter(
        input_path=raw_path,
        output_path=out_path,
        cache_dir=tmp_path / "cache",
        industry="fintech_freelance",
        trends_provider=_TinyBenchmarkProvider(),
        bridge_terms=["paypal fee calculator"],
        delay_sec=0.0,
    )
    by_kw = {c["keyword"]: c for c in res["candidates"]}
    # Anchor scale for stripe = (10/20) * (20/40) = 0.25
    assert by_kw["solo recovers calc"]["normalized_interest"] == pytest.approx(100.0)
    assert by_kw["solo recovers calc"]["cross_industry_interest"] == pytest.approx(25.0)
    assert by_kw["solo recovers calc"]["demand_status"] == "measured"

    # Bridge: (12/24)*50 * paypal_scale(0.5) = 12.5 cross_industry; / 0.25 = 50.0 normalized
    assert by_kw["bridge recovers calc"]["cross_industry_interest"] == pytest.approx(12.5)
    assert by_kw["bridge recovers calc"]["normalized_interest"] == pytest.approx(50.0)
    assert by_kw["bridge recovers calc"]["demand_bridge_keyword"] == "paypal fee calculator"
    assert by_kw["bridge recovers calc"]["demand_status"] == "measured"

    # Unmeasurable calc: must never fabricate fake demand; flows to Step 4 as UNKNOWN_DEMAND
    assert by_kw["unmeasurable calc"]["normalized_interest"] is None
    assert by_kw["unmeasurable calc"]["cross_industry_interest"] is None
    assert by_kw["unmeasurable calc"]["demand_status"] == "unknown"

    # Verify Step 4 turns unmeasurable calc into UNKNOWN_DEMAND
    df = rank_opportunities_dataframe(
        [
            {
                **by_kw["unmeasurable calc"],
                "audit": _make_v3_audit("unmeasurable calc", verdict="BUILD").model_dump(),
            }
        ]
    )
    assert df.loc[0, "verdict"] == "UNKNOWN_DEMAND"


def test_52w_trend_threshold_empty_trends_not_cached_and_custom_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixes 7 & 8: 52w-vs-52w 20% rule, <26 non-zero unknown, empty Trends uncached, custom provider."""
    monkeypatch.setattr(
        config,
        "INDUSTRY_CONFIGS",
        {"dev_ai": {"benchmark": "regex tester", "rpm_tier": "High", "seeds": ["jwt"]}},
    )
    # 52w-vs-52w: +15% stays "stable", +25% becomes "growing", <26 non-zero becomes "unknown".
    series_15pct = [20.0] * 52 + [23.0] * 52
    assert analyze_interest_series(series_15pct)["trend_slope"] == "stable"
    series_25pct = [20.0] * 52 + [25.0] * 52
    assert analyze_interest_series(series_25pct)["trend_slope"] == "growing"
    series_sparse = [0.0] * 90 + [15.0] * 14
    assert analyze_interest_series(series_sparse)["trend_slope"] == "unknown"
    # Legacy 262-pt cache with trailing partial week gets trimmed when complete_weeks_only=False.
    legacy_series = [20.0] * 261 + [999.0]
    assert analyze_interest_series(legacy_series, complete_weeks_only=False)["peak_interest"] == pytest.approx(20.0)

    # Seed a legacy empty cache file and verify it is treated as miss & never re-cached on empty.
    cache_dir = tmp_path / "cache"
    trends_cache = DiskCache(cache_dir, namespace="trends")
    from pipeline.step2_trends import make_batch_cache_key

    key = make_batch_cache_key(["jwt validator"], benchmark_keyword="regex tester")
    trends_cache.set(key, {"series": {"jwt validator": [], "regex tester": []}})
    legacy_cache_file = trends_cache.path_for(key)

    class _EmptyThenValidProvider:
        def __init__(self) -> None:
            self.calls = 0

        def fetch_interest_over_time(self, keywords, timeframe, geo):
            self.calls += 1
            return ({kw: [] for kw in keywords}, True)

    raw_path = tmp_path / "1_raw.json"
    out_path = tmp_path / "2_trends.json"
    raw_path.write_text(
        json.dumps({"keywords": [{"keyword": "jwt validator", "industry": "dev_ai"}]}),
        encoding="utf-8",
    )
    provider = _EmptyThenValidProvider()
    res = run_trends_filter(
        input_path=raw_path,
        output_path=out_path,
        cache_dir=cache_dir,
        trends_provider=provider,
        delay_sec=0.0,
    )
    assert provider.calls == 1
    assert res["candidates"][0]["demand_status"] == "unknown"
    assert res["candidates"][0]["normalized_interest"] is None
    # New code must NOT write empty responses to cache.
    if legacy_cache_file.exists():
        # Legacy pre-seeded file wasn't overwritten with another empty response.
        data = json.loads(legacy_cache_file.read_text(encoding="utf-8"))
        assert "complete_weeks_only" not in (data.get("metadata") or {})


def test_navigational_overrides_one_line_fact_and_competition_score(tmp_path: Path) -> None:
    """Fixes 1, 3-split, 9, 12: big_site_tool vs small_site_tool, no allowlist, force-skip, 1-line fact."""
    from pipeline.step3_serp_audit import apply_audit_guardrails

    assert not hasattr(config, "NON_NAVIGATIONAL_ALLOWLIST")

    small_site_classes = [
        SerpResultClassification(position=1, domain="reddit.com", category="forum"),
        SerpResultClassification(position=2, domain="blog.example", category="article"),
        SerpResultClassification(position=3, domain="tinyhobby.example", category="small_site_tool"),
    ]
    big_site_classes = [
        SerpResultClassification(position=1, domain="omnicalculator.com", category="big_site_tool"),
        SerpResultClassification(position=2, domain="official.example", category="official_page"),
        SerpResultClassification(position=3, domain="calculator.net", category="big_site_tool"),
    ]
    assert compute_competition_score(small_site_classes) > compute_competition_score(big_site_classes)
    # Page full of small_site_tools scores 5.0 vs big_site_tools 1.0.
    all_small = [SerpResultClassification(position=i, domain=f"hobby{i}.example", category="small_site_tool") for i in range(1, 6)]
    all_big = [SerpResultClassification(position=i, domain="omnicalculator.com", category="big_site_tool") for i in range(1, 6)]
    assert compute_competition_score(all_small) == 5.0
    assert compute_competition_score(all_big) == 1.0

    # Misclassified small_site_tool on omnicalculator.com upgrades deterministically to big_site_tool.
    base = SerpAuditResult(
        keyword="test tool",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        result_classifications=[
            SerpResultClassification(position=1, domain="www.omnicalculator.com", category="small_site_tool"),
            SerpResultClassification(position=2, domain="tinyhobby.example", category="small_site_tool"),
        ],
        weakness_reasons=["Small site #2"],
        execution_type="Client-Side",
        verdict="BUILD",
    )
    upgraded = apply_audit_guardrails(base, "test tool")
    assert upgraded.result_classifications[0].category == "big_site_tool"
    assert upgraded.result_classifications[1].category == "small_site_tool"

    # Hardcoded NAVIGATIONAL_FORCE_SKIP list is gone; general root-domain concentration (>=3/5) forces SKIP.
    assert not hasattr(config, "NAVIGATIONAL_FORCE_SKIP")
    brand_dominated = base.model_copy(
        update={
            "keyword": "generic product pricing",
            "result_classifications": [
                SerpResultClassification(position=1, domain="brand.example", category="official_page"),
                SerpResultClassification(position=2, domain="docs.brand.example", category="article"),
                SerpResultClassification(position=3, domain="www.brand.example", category="article"),
                SerpResultClassification(position=4, domain="indie1.example", category="forum"),
                SerpResultClassification(position=5, domain="indie2.example", category="article"),
            ],
        }
    )
    g_dom = apply_audit_guardrails(brand_dominated, "generic product pricing")
    assert g_dom.is_navigational is True
    assert g_dom.verdict == "SKIP"

    # Without allowlist, raw navigational decision from classifier is respected (no silent un-skipping).
    raw_nav = base.model_copy(update={"keyword": "stripe fee calculator", "is_navigational": True, "verdict": "SKIP"})
    g_raw = apply_audit_guardrails(raw_nav, "stripe fee calculator")
    assert g_raw.is_navigational is True
    assert g_raw.verdict == "SKIP"

    # 1-line fact forces SKIP.
    fact = base.model_copy(update={"answered_by_one_line_fact": True, "verdict": "BUILD"})
    assert apply_audit_guardrails(fact, "how many feet in a meter").verdict == "SKIP"


def test_duplicate_merging_plurals_and_url_overlap() -> None:
    """Fix 7 & 11: Greedy non-chaining duplicate merge, word order + to/for preserved."""
    # Word order & prepositions ("to", "for") are preserved; pure fluff ("online", "free") stripped.
    assert canonicalize_for_dedup("yaml to json") != canonicalize_for_dedup("json to yaml")
    assert canonicalize_for_dedup("wire gauge for generator") != canonicalize_for_dedup("wire gauge")
    assert canonicalize_for_dedup("online free fiverr fees") == canonicalize_for_dedup("fiverr fee")
    assert canonicalize_for_dedup("stripe fee calculator") != canonicalize_for_dedup("stripe fee converter")

    # Non-chaining test:
    # A (norm=90) has {u1, u2, u3, u4, u5}
    # B (norm=60) shares 3 URLs with A ({u1, u2, u3}) + has {x1, x2} -> merges into A
    # C (norm=40) shares 3 URLs with B ({u3, x1, x2}) BUT only 1 URL with A ({u3}) -> NO chaining, stays separate!
    opps = [
        {
            "keyword": "fiverr fees",
            "normalized_interest": 90.0,
            "organic_results": [{"link": f"https://u{i}.example/p"} for i in range(1, 6)],
        },
        {
            "keyword": "fiverr fee",
            "normalized_interest": 45.0,
            "organic_results": [{"link": "https://other.example/x"}],
        },
        {
            "keyword": "fiverr seller math",
            "normalized_interest": 60.0,
            "organic_results": [
                {"link": "https://www.u1.example/p/"},
                {"link": "https://u2.example/p"},
                {"link": "https://u3.example/p"},
                {"link": "https://x1.example/x"},
                {"link": "https://x2.example/x"},
            ],
        },
        {
            "keyword": "adjacent chain keyword",
            "normalized_interest": 40.0,
            "organic_results": [
                {"link": "https://u3.example/p"},
                {"link": "https://x1.example/x"},
                {"link": "https://x2.example/x"},
                {"link": "https://y1.example/y"},
                {"link": "https://y2.example/y"},
            ],
        },
    ]

    merged = merge_duplicate_opportunities(opps)
    assert len(merged) == 2
    by_kw = {m["keyword"]: m for m in merged}
    assert "fiverr fees" in by_kw
    assert set(by_kw["fiverr fees"]["variants"]) == {"fiverr fee", "fiverr seller math"}
    assert "adjacent chain keyword" in by_kw
    assert by_kw["adjacent chain keyword"]["variants"] == []


def test_blueprint_prompt_rules_and_strict_validation_failure(tmp_path: Path) -> None:
    """Fixes 13, 14, 15: Ad-supported static-page prompt rules + strict validation error before caching."""
    tools = [
        {"keyword": "dmarc checker", "industry": "infra_dns", "weakness_reasons": ["Forum #1"], "top_domains": ["reddit.com"]},
        {"keyword": "spf validator", "industry": "infra_dns", "weakness_reasons": ["Blog #1"], "top_domains": ["blog.example"]},
    ]
    prompt = build_blueprint_prompt(tools)
    assert "ad-supported" in prompt.lower()
    assert "never claim or propose 'ad-free'" in prompt.lower()
    assert "never recommend a single-page application" in prompt.lower()
    assert "static or pre-rendered" in prompt.lower()

    # Blueprint missing "spf validator" must fail loudly and must NOT be written to cache.
    bad_bp = SiteBlueprint(
        executive_summary="Missing one",
        top_recommended_hub="DNS Hub",
        clusters=[
            NicheCluster(
                niche_name="DNS Hub",
                site_concept="Static DNS site",
                target_audience="Sysadmins",
                primary_rpm_tier="High",
                monetization_strategy="Ads",
                shared_architecture="Static HTML per tool",
                internal_linking_strategy="Footer links",
                tools=[
                    BlueprintToolPlan(
                        keyword="dmarc checker",
                        tool_name="DMARC Checker",
                        url_slug="/dmarc-checker",
                        page_title="DMARC Checker",
                        execution_type="Oracle-Backend",
                        mvp_scope="Check DMARC",
                        differentiator="Forum #1",
                    )
                ],
            )
        ],
        recommended_build_order=["dmarc checker"],
    )
    bp_cache = DiskCache(tmp_path / "cache", namespace="blueprint")
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(parsed=bad_bp, text="")

    with pytest.raises(BlueprintValidationError):
        generate_site_blueprint(
            top_tools=tools,
            cache=bp_cache,
            gemini_api_key="test-key",
            client=fake_client,
        )
    assert list((tmp_path / "cache" / "blueprint").glob("*.json")) == []

    # Duplicate keyword validation also fails loudly.
    dup_bp = bad_bp.model_copy(deep=True)
    dup_bp.clusters[0].tools.append(dup_bp.clusters[0].tools[0].model_copy())
    with pytest.raises(BlueprintValidationError, match="duplicate"):
        validate_blueprint_tools(dup_bp, tools)


def test_step3_full_and_interrupted_runs_preserve_existing_rows(tmp_path: Path) -> None:
    """Fix 4: Full step 3 runs and interrupted partial runs never delete wave 2 or unreached rows."""
    trends_path = tmp_path / "2_trends.json"
    audited_path = tmp_path / "3_audited.json"
    wave2_path = tmp_path / "3b_wave2.json"
    cache_dir = tmp_path / "cache"

    # Existing file contains a Wave 2 dev_ai row + an unreached infra_dns row.
    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "wave2 hidden tool",
                        "industry": "dev_ai",
                        "source": "wave2",
                        "audit": _make_v3_audit("wave2 hidden tool", verdict="BUILD").model_dump(),
                    },
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "unreached infra row",
                        "industry": "infra_dns",
                        "audit": _make_v3_audit("unreached infra row", verdict="BUILD").model_dump(),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    trends_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {"keyword": "new dev tool", "industry": "dev_ai", "normalized_interest": 60.0},
                    {"keyword": "boom second tool", "industry": "infra_dns", "normalized_interest": 50.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    serp_resp = MagicMock()
    serp_resp.json.return_value = {"organic": [{"position": 1, "title": "Blog", "link": "https://b.example/1", "snippet": "S"}]}
    serp_resp.raise_for_status = MagicMock()
    mock_session = MagicMock()
    mock_session.post.return_value = serp_resp

    raw_nav_audit = _make_v3_audit("new dev tool", verdict="BUILD")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=raw_nav_audit, text=""),
        RuntimeError("Simulated mid-run interrupt"),
    ]

    with pytest.raises(RuntimeError, match="Simulated mid-run interrupt"):
        run_serp_audit(
            input_path=trends_path,
            output_path=audited_path,
            wave2_output_path=wave2_path,
            cache_dir=cache_dir,
            industry="all",
            serper_api_key="test-serper",
            gemini_api_key="test-gemini",
            session=mock_session,
            genai_client_factory=lambda _k: mock_client,
            gemini_delay_sec=0.0,
        )

    after_interrupt = json.loads(audited_path.read_text(encoding="utf-8"))["opportunities"]
    kws_after_interrupt = {o["keyword"] for o in after_interrupt}
    assert kws_after_interrupt == {"wave2 hidden tool", "unreached infra row", "new dev tool"}
    new_row = next(o for o in after_interrupt if o["keyword"] == "new dev tool")
    assert "raw_is_navigational" in new_row["audit"]
    assert new_row["audit"]["verdict"] == "CANDIDATE"

    # Now finish full industry="all" run cleanly — must STILL preserve wave 2 & unreached rows.
    mock_client2 = MagicMock()
    mock_client2.models.generate_content.side_effect = [
        SimpleNamespace(parsed=_make_v3_audit("boom second tool", verdict="BUILD"), text=""),
    ]
    res = run_serp_audit(
        input_path=trends_path,
        output_path=audited_path,
        wave2_output_path=wave2_path,
        cache_dir=cache_dir,
        industry="all",
        serper_api_key="test-serper",
        gemini_api_key="test-gemini",
        session=mock_session,
        genai_client_factory=lambda _k: mock_client2,
        gemini_delay_sec=0.0,
    )
    final_kws = {o["keyword"] for o in res["opportunities"]}
    assert final_kws == {"wave2 hidden tool", "unreached infra row", "new dev tool", "boom second tool"}


def test_anchor_scaling_refuses_sub10_and_uses_midpoint_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 6: Do not trust anchor ratios when either term reads <10; resolve via mid-sized bridge."""
    from pipeline.step2_trends import compute_industry_anchor_scales

    monkeypatch.setattr(
        config,
        "INDUSTRY_CONFIGS",
        {
            "dev_ai": {"benchmark": "regex tester", "rpm_tier": "High", "seeds": ["jwt"]},
            "fintech_freelance": {"benchmark": "stripe fee calculator", "rpm_tier": "High", "seeds": ["stripe fee"]},
            "dead_tiny": {"benchmark": "ultra obscure bench", "rpm_tier": "High", "seeds": ["x"]},
        },
    )

    class _BridgeProvider:
        def fetch_interest_over_time(self, keywords, timeframe, geo):
            s = set(keywords)
            # Direct fintech vs global_anchor: stripe reads 1.5 (< 10!) vs regex 60 -> UNTRUSTED.
            if s == {"stripe fee calculator", "regex tester"}:
                return ({"stripe fee calculator": [1.5] * 105, "regex tester": [60.0] * 105}, False)
            # Bridge calibration: paypal fee calculator vs regex tester -> both >= 10 (15 vs 60 -> 0.25x).
            if s == {"paypal fee calculator", "regex tester"}:
                return ({"paypal fee calculator": [15.0] * 105, "regex tester": [60.0] * 105}, False)
            # Fintech vs bridge: stripe vs paypal -> both >= 10 (20 vs 50 -> 0.40x).
            if s == {"stripe fee calculator", "paypal fee calculator"}:
                return ({"stripe fee calculator": [20.0] * 105, "paypal fee calculator": [50.0] * 105}, False)
            # Ultra obscure bench reads <10 everywhere -> must remain None.
            return ({kw: ([0.5] * 105 if kw == "ultra obscure bench" else [50.0] * 105) for kw in keywords}, False)

    scales, _, _, _, hit_rl = compute_industry_anchor_scales(
        ["dev_ai", "fintech_freelance", "dead_tiny"],
        cache=DiskCache(tmp_path / "cache", namespace="trends"),
        bridge_terms=["paypal fee calculator"],
        trends_provider=_BridgeProvider(),
        delay_sec=0.0,
    )
    assert hit_rl is False
    assert scales["dev_ai"] == 1.0
    # 0.40 * 0.25 = 0.10 (trusted 2-hop via >=10 on both hops, never trusting the 1.5 direct reading!)
    assert scales["fintech_freelance"] == pytest.approx(0.10)
    assert scales["dead_tiny"] is None


def test_percentile_demand_no_cap_above_100_and_200() -> None:
    """Fix 2: Demand points scale by percentile rank among BUILD candidates with zero caps."""
    opps = [
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": f"tool val {val}",
            "industry": "dev_ai",
            "monthly_searches": int(val * 10),
            "normalized_interest": val,
            "cross_industry_interest": val,
            "trend_slope": "stable",
            "audit": _make_v3_audit(f"tool val {val}", verdict="BUILD", categories=["forum", "article"]).model_dump(),
        }
        for val in (30.0, 120.0, 350.0, 1500.0)
    ]
    df = rank_opportunities_dataframe(opps)
    assert all(v == "BUILD" for v in df["verdict"])
    scores = dict(zip(df["keyword"], df["composite_score"]))
    # Same competition/trend/RPM -> scores MUST strictly increase with demand above 100 and 200!
    assert scores["tool val 1500.0"] > scores["tool val 350.0"] > scores["tool val 120.0"] > scores["tool val 30.0"]


def test_dedup_keeps_build_over_higher_interest_stale_or_skip() -> None:
    """Bug-fix 1: Valid BUILD row beats higher-interest stale/SKIP duplicates sharing >=3 URLs."""
    shared_urls = [{"link": f"https://shared{i}.example/calc"} for i in range(1, 5)]
    opps = [
        {
            "keyword": "paypal fee calculator 2024",
            "normalized_interest": 95.0,
            "cross_industry_interest": 95.0,
            "organic_results": shared_urls,
            "audit": _make_v3_audit("paypal fee calculator 2024", verdict="BUILD").model_dump(),
        },
        {
            "keyword": "paypal widget info",
            "normalized_interest": 90.0,
            "cross_industry_interest": 90.0,
            "organic_results": shared_urls,
            "audit": _make_v3_audit("paypal widget info", verdict="SKIP", google_widget_blocks_clicks=True).model_dump(),
        },
        {
            "keyword": "paypal seller fee calc",
            "monthly_searches": 500,
            "normalized_interest": 45.0,
            "cross_industry_interest": 45.0,
            "organic_results": shared_urls,
            "audit": _make_v3_audit("paypal seller fee calc", verdict="BUILD").model_dump(),
        },
    ]
    merged = merge_duplicate_opportunities(opps)
    assert len(merged) == 1
    assert merged[0]["keyword"] == "paypal seller fee calc"
    assert set(merged[0]["variants"]) == {"paypal fee calculator 2024", "paypal widget info"}


def test_measure_pair_ratio_empty_series_and_anchor_429_propagates_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug-fix 2: Empty partial Trends series doesn't crash, and anchor 429 sets partial=True."""
    from pipeline.step2_trends import _measure_pair_ratio, compute_industry_anchor_scales

    cache = DiskCache(tmp_path / "cache", namespace="trends")

    class _PartialEmptyProvider:
        def fetch_interest_over_time(self, keywords, timeframe, geo):
            # Term non-empty, ref missing/empty -> analyze_interest_series["avg_interest"] == None
            return ({keywords[0]: [25.0] * 105, config.TRENDS_GLOBAL_ANCHOR: []}, False)

    ratio, t_avg, r_avg, _, _ = _measure_pair_ratio(
        "some bench",
        config.TRENDS_GLOBAL_ANCHOR,
        cache=cache,
        min_reliable_avg=10.0,
        provider=_PartialEmptyProvider(),
        trendreq_factory=None,
        delay_sec=0.0,
        max_retries=0,
        backoff_base_sec=0.0,
    )
    assert ratio is None
    assert t_avg == 25.0
    assert r_avg == 0.0

    # Anchor 429 propagates hit_rate_limit=True and preserves existing 2_trend_filtered.json.
    monkeypatch.setattr(
        config,
        "INDUSTRY_CONFIGS",
        {"infra_dns": {"benchmark": "dns lookup", "rpm_tier": "High", "seeds": ["dmarc"]}},
    )
    raw_path = tmp_path / "1_raw.json"
    out_path = tmp_path / "2_trends.json"
    raw_path.write_text(
        json.dumps({"keywords": [{"keyword": "dmarc checker", "industry": "infra_dns"}]}),
        encoding="utf-8",
    )
    out_path.write_text(
        json.dumps({"candidates": [{"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "existing row", "industry": "infra_dns", "cross_industry_interest": 30.0}]}),
        encoding="utf-8",
    )

    class _RateLimitedAnchorProvider:
        def fetch_interest_over_time(self, keywords, timeframe, geo):
            raise TooManyRequestsError(message="429", response=MagicMock(status_code=429))

    scales, _, _, _, hit_rl = compute_industry_anchor_scales(
        ["infra_dns"],
        cache=DiskCache(tmp_path / "c2", namespace="trends"),
        trends_provider=_RateLimitedAnchorProvider(),
        delay_sec=0.0,
        max_retries=0,
        backoff_base_sec=0.0,
    )
    assert hit_rl is True
    assert scales["infra_dns"] is None

    res = run_trends_filter(
        input_path=raw_path,
        output_path=out_path,
        cache_dir=tmp_path / "c3",
        industry="infra_dns",
        trends_provider=_RateLimitedAnchorProvider(),
        delay_sec=0.0,
        max_retries=0,
        backoff_base_sec=0.0,
    )
    assert res["partial"] is True
    assert [c["keyword"] for c in res["candidates"]] == ["existing row"]


def test_competition_score_floor_forces_skip_in_guardrails_and_ranking() -> None:
    """Bug-fix 3: competition_score < MIN_BUILD_COMPETITION_SCORE forces SKIP in guardrails and Step 4."""
    from pipeline.step3_serp_audit import apply_audit_guardrails

    big_serp = [
        SerpResultClassification(position=1, domain="www.omnicalculator.com", category="small_site_tool"),
        SerpResultClassification(position=2, domain="calculator.net", category="small_site_tool"),
        SerpResultClassification(position=3, domain="calculatorsoup.com", category="official_page"),
    ]
    raw_audit = SerpAuditResult(
        keyword="percentage calc",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        result_classifications=big_serp,
        weakness_reasons=["All major tools"],
        execution_type="Client-Side",
        verdict="BUILD",
    )
    guarded = apply_audit_guardrails(raw_audit, "percentage calc")
    assert compute_competition_score(guarded.result_classifications) < config.MIN_BUILD_COMPETITION_SCORE
    assert guarded.verdict == "SKIP"

    # Also enforced directly in Step 4 ranking even on pre-existing BUILD rows.
    df = rank_opportunities_dataframe(
        [
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": "percentage calc",
                "industry": "dev_ai",
                "normalized_interest": 80.0,
                "cross_industry_interest": 80.0,
                "trend_slope": "stable",
                "audit": raw_audit.model_dump(),
            }
        ]
    )
    assert df.loc[0, "verdict"] == "SKIP"
    assert "MIN_BUILD_COMPETITION_SCORE" in df.loc[0, "weakness_reasons"]


def test_llm_rpd_exhausted_fail_fast_and_used_model_recording(tmp_path: Path) -> None:
    """Bug-fix 4: No retry sleep when all models exhausted or final fallback hits RPD; caches actual model."""
    from pipeline.step3_serp_audit import _audit_serp_with_gemini_raw

    exhausted = {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}
    mock_client = MagicMock()
    with patch("utils.llm.time.sleep") as mock_sleep, pytest.raises(RuntimeError, match="exhausted"):
        generate_structured_json(
            prompt="test",
            schema=SerpAuditResult,
            model_name="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite"],
            temperature=0.1,
            api_key="test-key",
            client=mock_client,
            exhausted_models=exhausted,
        )
    mock_client.models.generate_content.assert_not_called()
    mock_sleep.assert_not_called()

    # Final fallback hitting RPD raises immediately without 35s sleep.
    rpd_err = RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel exceeded")
    mock_client.models.generate_content.side_effect = [rpd_err]
    with patch("utils.llm.time.sleep") as mock_sleep2, pytest.raises(RuntimeError, match="GenerateRequestsPerDay"):
        generate_structured_json(
            prompt="test",
            schema=SerpAuditResult,
            model_name="gemini-3.5-flash",
            fallback_models=[],
            temperature=0.1,
            api_key="test-key",
            client=mock_client,
            exhausted_models=set(),
        )
    mock_sleep2.assert_not_called()

    # Fallback success records actual model used in cache key + metadata.
    expected = _make_v3_audit("jwt parser", verdict="BUILD")
    mock_client.models.generate_content.side_effect = [
        rpd_err,
        SimpleNamespace(parsed=expected, text=expected.model_dump_json()),
    ]
    gem_cache = DiskCache(tmp_path / "cache", namespace="gemini")
    serp_summary = {"organic_results": []}
    _, guarded, from_cache, _ = _audit_serp_with_gemini_raw(
        keyword="jwt parser",
        serp_summary=serp_summary,
        cache=gem_cache,
        gemini_api_key="k",
        client=mock_client,
        model_name="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.1-flash-lite"],
        exhausted_models=set(),
    )
    assert from_cache is False
    assert guarded.keyword == "jwt parser"
    from utils.cache import compute_md5

    fallback_key = {
        "keyword": "jwt parser",
        "model": "gemini-3.1-flash-lite",
        "prompt_version": SERP_AUDIT_PROMPT_VERSION,
        "serp_md5": compute_md5(serp_summary),
    }
    assert gem_cache.has(fallback_key) is True
    _, _, hit_cached, _ = _audit_serp_with_gemini_raw(
        keyword="jwt parser",
        serp_summary=serp_summary,
        cache=gem_cache,
        gemini_api_key="k",
        client=mock_client,
        model_name="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.1-flash-lite"],
    )
    assert hit_cached is True


def test_sitemap_miner_skips_transient_error_caching_and_purges_stale_all(tmp_path: Path) -> None:
    """Bug-fix 5: Do not cache status 0 or 5xx sitemap fetches; industry='all' purges stale keywords."""
    import requests as req_mod
    from pipeline.step3b_sitemap_miner import _fetch_text_cached

    sm_cache = DiskCache(tmp_path / "cache", namespace="sitemaps")
    sess = MagicMock()
    sess.get.side_effect = [
        req_mod.Timeout("timed out"),
        SimpleNamespace(status_code=503, text="Service Unavailable"),
        SimpleNamespace(status_code=404, text="Not Found"),
        SimpleNamespace(status_code=200, text="<urlset/>"),
    ]

    s0, _, c0 = _fetch_text_cached("https://a.example/sitemap.xml", cache=sm_cache, session=sess, delay_sec=0.0)
    s503, _, c503 = _fetch_text_cached("https://b.example/sitemap.xml", cache=sm_cache, session=sess, delay_sec=0.0)
    s404, _, c404 = _fetch_text_cached("https://c.example/sitemap.xml", cache=sm_cache, session=sess, delay_sec=0.0)
    s200, _, c200 = _fetch_text_cached("https://d.example/sitemap.xml", cache=sm_cache, session=sess, delay_sec=0.0)

    assert (s0, c0) == (0, False)
    assert (s503, c503) == (503, False)
    assert (s404, c404) == (404, False)
    assert (s200, c200) == (200, False)
    assert sm_cache.has("https://a.example/sitemap.xml") is False
    assert sm_cache.has("https://b.example/sitemap.xml") is False
    assert sm_cache.has("https://c.example/sitemap.xml") is True
    assert sm_cache.has("https://d.example/sitemap.xml") is True

    # Full run with industry="all" replaces stale previously-mined junk keywords.
    audited_path = tmp_path / "3_audited.json"
    out_path = tmp_path / "3c_sitemap.json"
    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "keyword": "yaml validator",
                        "industry": "dev_ai",
                        "top_domains": ["indiedev.example"],
                        "audit": _make_v3_audit("yaml validator", verdict="BUILD").model_dump(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_path.write_text(
        json.dumps({"keywords": [{"keyword": "stale blocklisted junk", "industry": "infra_dns"}]}),
        encoding="utf-8",
    )
    sm_sess = MagicMock()
    sm_sess.get.return_value = SimpleNamespace(
        status_code=200,
        text="<urlset><url><loc>https://indiedev.example/json-diff-checker</loc></url></urlset>",
    )
    res = run_sitemap_miner(
        input_path=audited_path,
        output_path=out_path,
        cache_dir=tmp_path / "cache2",
        industry="all",
        session=sm_sess,
        delay_sec=0.0,
    )
    assert [k["keyword"] for k in res["keywords"]] == ["json diff checker"]


def test_blueprint_corrective_retry_and_exhausted_failure(tmp_path: Path) -> None:
    """Bug-fix 6: 1 corrective retry fixes missing keyword; 2 consecutive failures raise without caching."""
    tools = [
        {"keyword": "dmarc checker", "industry": "infra_dns", "weakness_reasons": ["Forum #1"], "top_domains": ["reddit.com"]},
        {"keyword": "spf validator", "industry": "infra_dns", "weakness_reasons": ["Blog #1"], "top_domains": ["blog.example"]},
    ]
    missing_bp = SiteBlueprint(
        executive_summary="Missing spf validator",
        top_recommended_hub="DNS Hub",
        clusters=[
            NicheCluster(
                niche_name="DNS Hub",
                site_concept="Static DNS tools",
                target_audience="Sysadmins",
                primary_rpm_tier="High",
                monetization_strategy="Ads",
                shared_architecture="Static HTML per tool",
                internal_linking_strategy="Footer links",
                tools=[
                    BlueprintToolPlan(
                        keyword="dmarc checker",
                        tool_name="DMARC Checker",
                        url_slug="/dmarc-checker",
                        page_title="DMARC Checker",
                        execution_type="Oracle-Backend",
                        mvp_scope="Check DMARC",
                        differentiator="Forum #1",
                    )
                ],
            )
        ],
        recommended_build_order=["dmarc checker"],
    )
    fixed_bp = missing_bp.model_copy(deep=True)
    fixed_bp.clusters[0].tools.append(
        BlueprintToolPlan(
            keyword="spf validator",
            tool_name="SPF Validator",
            url_slug="/spf-validator",
            page_title="SPF Validator",
            execution_type="Oracle-Backend",
            mvp_scope="Validate SPF",
            differentiator="Blog #1",
        )
    )
    fixed_bp.recommended_build_order.append("spf validator")

    bp_cache = DiskCache(tmp_path / "cache", namespace="blueprint")
    retry_client = MagicMock()
    retry_client.models.generate_content.side_effect = [
        SimpleNamespace(parsed=missing_bp, text=""),
        SimpleNamespace(parsed=fixed_bp, text=""),
    ]
    bp, from_cache = generate_site_blueprint(
        top_tools=tools,
        cache=bp_cache,
        gemini_api_key="k",
        client=retry_client,
    )
    assert from_cache is False
    assert retry_client.models.generate_content.call_count == 2
    assert "CORRECTION REQUIRED" in retry_client.models.generate_content.call_args_list[1].kwargs["contents"]
    assert len(bp.clusters[0].tools) == 2
    assert len(list((tmp_path / "cache" / "blueprint").glob("*.json"))) == 1


def test_canonicalize_singularizes_izes_azes_ozes_and_wave2_merge(tmp_path: Path) -> None:
    """Bug-fix 7 & cleanup: -izes/-azes/-ozes singularization and atomic Wave 2 upsert precedence."""
    assert canonicalize_for_dedup("audio file sizes") == canonicalize_for_dedup("audio file size")
    assert canonicalize_for_dedup("puzzle mazes") == "puzzle maze"
    assert canonicalize_for_dedup("hourly dozes") == "hourly doze"
    assert canonicalize_for_dedup("quarterly taxes") == "quarterly tax"
    assert canonicalize_for_dedup("door buzzes") == "door buzz"

    w1 = tmp_path / "3_audited.json"
    w2 = tmp_path / "3_wave2.json"
    w1.write_text(json.dumps({"opportunities": [{"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "tool a", "audit": {"verdict": "SKIP"}}]}), encoding="utf-8")
    w2.write_text(json.dumps({"opportunities": [{"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "tool a", "audit": {"verdict": "BUILD"}}]}), encoding="utf-8")
    merged = cli.merge_audited_opportunities(w1, w2)
    assert merged["build_count"] == 1
    assert merged["opportunities"][0]["audit"]["verdict"] == "BUILD"


def test_domain_strength_counts_for_all_result_categories() -> None:
    """Item 2: Domain strength affects every result category (articles, forums, official, other, tools)."""
    from pipeline.step3_serp_audit import apply_audit_guardrails

    # Articles on authority sites like irs.gov / investopedia.com must NOT score 7.5/10 "easy"
    authority_articles = [
        SerpResultClassification(position=1, domain="www.irs.gov", category="article"),
        SerpResultClassification(position=2, domain="www.investopedia.com", category="article"),
        SerpResultClassification(position=3, domain="www.nerdwallet.com", category="article"),
    ]
    indie_articles = [
        SerpResultClassification(position=1, domain="indieblog1.example", category="article"),
        SerpResultClassification(position=2, domain="indieblog2.example", category="article"),
        SerpResultClassification(position=3, domain="indieblog3.example", category="article"),
    ]
    auth_score = compute_competition_score(authority_articles)
    indie_score = compute_competition_score(indie_articles)
    assert auth_score == pytest.approx(2.5)
    assert indie_score == pytest.approx(7.5)
    assert auth_score < config.MIN_BUILD_COMPETITION_SCORE

    # Forums: indie forum (10.0) > major platform forum like reddit.com (6.5) > authority forum (5.0)
    indie_forum = compute_competition_score([SerpResultClassification(position=1, domain="nicheforum.example", category="forum")])
    reddit_forum = compute_competition_score([SerpResultClassification(position=1, domain="www.reddit.com", category="forum")])
    auth_forum = compute_competition_score([SerpResultClassification(position=1, domain="community.shopify.com", category="forum")])
    assert indie_forum > reddit_forum > auth_forum

    # Non-tool categories on .gov / .edu sites also count as authority
    gov_other = compute_competition_score([SerpResultClassification(position=1, domain="pvwatts.nlr.gov", category="other")])
    indie_other = compute_competition_score([SerpResultClassification(position=1, domain="indiedir.example", category="other")])
    assert gov_other < indie_other

    # Guardrail forces SKIP when strong authority articles push competition below MIN_BUILD_COMPETITION_SCORE
    raw_audit = SerpAuditResult(
        keyword="quarterly tax rules",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        result_classifications=authority_articles,
        weakness_reasons=["Articles only"],
        execution_type="Client-Side",
        verdict="BUILD",
    )
    guarded = apply_audit_guardrails(raw_audit, "quarterly tax rules")
    assert guarded.verdict == "SKIP"

    df = rank_opportunities_dataframe(
        [
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": "quarterly tax rules",
                "industry": "fintech_freelance",
                "normalized_interest": 50.0,
                "cross_industry_interest": 50.0,
                "trend_slope": "stable",
                "audit": raw_audit.model_dump(),
            }
        ]
    )
    assert df.loc[0, "competition_score"] == pytest.approx(2.5)
    assert df.loc[0, "verdict"] == "SKIP"


def test_cache_ttl_expiry_per_source_and_serper_num_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 4: DiskCache enforces per-namespace max age and Serper cache key includes `num`."""
    from datetime import datetime, timedelta, timezone
    import utils.cache as cache_mod
    from pipeline.step2_trends import _read_trends_cache_entry, make_batch_cache_key
    from pipeline.step3_serp_audit import fetch_serper_serp, make_serper_cache_key

    base_now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: base_now)

    serp_cache = DiskCache(tmp_path / "cache", namespace="serper")
    ac_cache = DiskCache(tmp_path / "cache", namespace="autocomplete")
    tr_cache = DiskCache(tmp_path / "cache", namespace="trends")

    assert config.CACHE_MAX_AGE_DAYS["serper"] is None
    assert serp_cache.max_age_days is None
    assert ac_cache.max_age_days == config.CACHE_MAX_AGE_DAYS["autocomplete"]

    # Serper keys with num=5 vs num=10 are distinct, AND num=10 reuses cached num=5 SERPs!
    k5 = make_serper_cache_key("jwt decoder", gl="us", num_results=5)
    k10 = make_serper_cache_key("jwt decoder", gl="us", num_results=10)
    assert k5 != k10
    payload5 = {"organic": [{"position": i, "link": f"https://five{i}.com"} for i in range(1, 6)]}
    serp_cache.set(k5, payload5, metadata={"num": 5})

    mock_session = MagicMock()
    mock_session.post.return_value = MagicMock(
        json=lambda: {"organic": [{"position": i, "link": f"https://ex{i}.com"} for i in range(1, 11)]}
    )
    # Requesting num=10 reuses the cached 5-result SERP without calling Serper API.
    res_reused, from_cache_reused = fetch_serper_serp(
        "jwt decoder",
        serp_cache,
        serper_api_key="test-key",
        session=mock_session,
        gl="us",
        num_results=10,
    )
    assert from_cache_reused is True
    assert res_reused == payload5
    assert mock_session.post.call_count == 0

    # Cold keyword without 5-result cache fetches 10 results and stores under num=10 key.
    res10, from_cache_10 = fetch_serper_serp(
        "cold keyword",
        serp_cache,
        serper_api_key="test-key",
        session=mock_session,
        gl="us",
        num_results=10,
    )
    assert from_cache_10 is False
    assert len(res10["organic"]) == 10
    assert mock_session.post.call_count == 1

    # Immediate re-fetch with num=10 hits cache.
    _, from_cache_10_again = fetch_serper_serp(
        "cold keyword",
        serp_cache,
        serper_api_key="test-key",
        session=mock_session,
        gl="us",
        num_results=10,
    )
    assert from_cache_10_again is True

    # Seed autocomplete (30d TTL) and trends (14d TTL) at base_now.
    ac_cache.set("jwt generator", {"suggestions": ["jwt generator"]})
    tr_key = make_batch_cache_key(["jwt generator"])
    tr_cache.set(tr_key, {"series": {"jwt generator": [20.0] * 104}}, metadata={"complete_weeks_only": True})

    # Advance clock 15 days -> trends (14d) expires, autocomplete (30d) stays valid, serper never expires.
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: base_now + timedelta(days=15))
    assert get_cached_serp("cold keyword", serp_cache, gl="us", num_results=10) == res10
    assert get_cached_serp("jwt decoder", serp_cache, gl="us", num_results=10) == payload5
    assert _read_trends_cache_entry(tr_cache, tr_key)[0] is None
    assert ac_cache.get("jwt generator") == {"suggestions": ["jwt generator"]}

    # Advance clock 365 days -> autocomplete expires, serper cache STILL never expires (even without cached_at).
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: base_now + timedelta(days=365))
    assert ac_cache.get("jwt generator") is None
    assert get_cached_serp("cold keyword", serp_cache, gl="us", num_results=10) == res10
    serp_p = serp_cache.path_for(make_serper_cache_key("cold keyword", gl="us", num_results=10))
    serp_raw = json.loads(serp_p.read_text(encoding="utf-8"))
    serp_raw.pop("cached_at", None)
    serp_p.write_text(json.dumps(serp_raw), encoding="utf-8")
    assert get_cached_serp("cold keyword", serp_cache, gl="us", num_results=10) == res10

    # Cache file lacking cached_at is treated as expired when TTL > 0.
    ac_cache.set("no ts", {"ok": True})
    p = ac_cache.path_for("no ts")
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw.pop("cached_at", None)
    p.write_text(json.dumps(raw), encoding="utf-8")
    assert ac_cache.get("no ts") is None


def test_schema_version_excludes_outdated_rows_from_storage_and_ranking(tmp_path: Path) -> None:
    """Item 5: Storage merging and Step 4 ranking exclude unversioned or outdated schema rows."""
    from utils.storage import merge_industry_records, upsert_records

    audited_path = tmp_path / "3_audited.json"
    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "keyword": "legacy unversioned tool",
                        "industry": "dev_ai",
                        "normalized_interest": 99.0,
                        "audit": {"keyword": "legacy unversioned tool", "weak_serp_score": 9, "verdict": "BUILD"},
                    },
                    {
                        "schema_version": 1,
                        "keyword": "old v1 tool",
                        "industry": "infra_dns",
                        "normalized_interest": 88.0,
                        "audit": _make_v3_audit("old v1 tool", verdict="BUILD").model_dump(),
                    },
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "current v2 dev tool",
                        "industry": "dev_ai",
                        "monthly_searches": 900,
                        "normalized_interest": 50.0,
                        "cross_industry_interest": 50.0,
                        "trend_slope": "stable",
                        "audit": _make_v3_audit("current v2 dev tool", verdict="BUILD").model_dump(),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 1) Step 4 ranking drops unversioned & v1 rows, ranking only current schema_version rows.
    raw_opps = json.loads(audited_path.read_text(encoding="utf-8"))["opportunities"]
    df = rank_opportunities_dataframe(raw_opps)
    assert list(df["keyword"]) == ["current v2 dev tool"]

    csv_path = tmp_path / "winning_tools.csv"
    md_path = tmp_path / "site_blueprint.md"
    bp_res = run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        cache_dir=tmp_path / "cache",
        gemini_api_key="test-key",
        genai_client_factory=lambda _k: MagicMock(
            models=MagicMock(
                generate_content=MagicMock(
                    return_value=SimpleNamespace(
                        parsed=SiteBlueprint(
                            executive_summary="Current rows only.",
                            top_recommended_hub="Dev Hub",
                            clusters=[
                                NicheCluster(
                                    niche_name="Dev Hub",
                                    site_concept="Static tools",
                                    target_audience="Devs",
                                    primary_rpm_tier="High",
                                    monetization_strategy="Ads",
                                    shared_architecture="Static HTML",
                                    internal_linking_strategy="Cross-links",
                                    tools=[
                                        BlueprintToolPlan(
                                            keyword="current v2 dev tool",
                                            tool_name="Current Dev Tool",
                                            url_slug="/current-dev-tool",
                                            page_title="Current Dev Tool",
                                            execution_type="Client-Side",
                                            mvp_scope="MVP",
                                            differentiator="Forum #1",
                                        )
                                    ],
                                )
                            ],
                            recommended_build_order=["current v2 dev tool"],
                        ),
                        text="",
                    )
                )
            )
        ),
    )
    assert bp_res["excluded_outdated_count"] == 2
    assert list(pd.read_csv(csv_path)["keyword"]) == ["current v2 dev tool"]

    # 2) storage.upsert_records & merge_industry_records also drop outdated rows on rerun.
    upserted = upsert_records(
        audited_path,
        list_key="opportunities",
        new_records=[
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": "new v2 tool",
                "industry": "infra_dns",
                "audit": _make_v3_audit("new v2 tool", verdict="BUILD").model_dump(),
            }
        ],
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    assert {r["keyword"] for r in upserted} == {"current v2 dev tool", "new v2 tool"}

    merged = merge_industry_records(
        audited_path,
        list_key="opportunities",
        new_records=[
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": "new v2 infra",
                "industry": "infra_dns",
            }
        ],
        industry="infra_dns",
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    assert {r["keyword"] for r in merged} == {"current v2 dev tool", "new v2 infra"}


def test_fallback_model_name_saved_in_audit_record_and_blueprint(tmp_path: Path) -> None:
    """Item 6: Fallback model that answered is recorded in Step 3 audit rows, Step 4 blueprint, and cache."""
    trend_path = tmp_path / "2_trends.json"
    audited_path = tmp_path / "3_audited.json"
    wave2_path = tmp_path / "3b_wave2.json"
    csv_path = tmp_path / "winning_tools.csv"
    md_path = tmp_path / "site_blueprint.md"
    cache_dir = tmp_path / "cache"

    trend_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "jwt token tester",
                        "industry": "dev_ai",
                        "normalized_interest": 40.0,
                        "cross_industry_interest": 40.0,
                        "avg_interest": 40.0,
                        "trend_slope": "stable",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    mock_session = MagicMock()
    mock_session.post.return_value = MagicMock(
        json=lambda: {
            "organic": [
                {"position": 1, "title": "Forum", "link": "https://forum.example/jwt", "snippet": "Help"}
            ]
        }
    )

    rpd_err = RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel exceeded")
    fallback_audit = _make_v3_audit("jwt token tester", verdict="BUILD")
    step3_client = MagicMock()
    step3_client.models.generate_content.side_effect = [
        rpd_err,
        SimpleNamespace(parsed=fallback_audit, text=fallback_audit.model_dump_json()),
    ]

    with patch("utils.llm.time.sleep"):
        res3 = run_serp_audit(
            input_path=trend_path,
            output_path=audited_path,
            wave2_output_path=wave2_path,
            cache_dir=cache_dir,
            serper_api_key="test-serper",
            gemini_api_key="test-gemini",
            session=mock_session,
            genai_client_factory=lambda _k: step3_client,
            gemini_delay_sec=0.0,
        )

    assert res3["opportunities"][0]["audit"]["model_used"] == config.GEMINI_FALLBACK_MODELS[0]
    assert len(list((cache_dir / "gemini").glob("*.json"))) == 1
    gem_cache_payload = json.loads(next((cache_dir / "gemini").glob("*.json")).read_text(encoding="utf-8"))
    assert gem_cache_payload["metadata"]["model"] == config.GEMINI_FALLBACK_MODELS[0]

    # Cached re-run of Step 3 must STILL report the fallback model, not main model.
    step3_client.models.generate_content.reset_mock()
    res3_cached = run_serp_audit(
        input_path=trend_path,
        output_path=audited_path,
        wave2_output_path=wave2_path,
        cache_dir=cache_dir,
        serper_api_key="test-serper",
        gemini_api_key="test-gemini",
        session=mock_session,
        genai_client_factory=lambda _k: step3_client,
        gemini_delay_sec=0.0,
    )
    assert res3_cached["gemini_cache_hits"] == 1
    assert res3_cached["opportunities"][0]["audit"]["model_used"] == config.GEMINI_FALLBACK_MODELS[0]

    # Step 4 blueprint fallback model is recorded both live and on cache hit.
    bp = SiteBlueprint(
        executive_summary="Dev hub.",
        top_recommended_hub="Dev Hub",
        clusters=[
            NicheCluster(
                niche_name="Dev Hub",
                site_concept="Static dev utilities",
                target_audience="Devs",
                primary_rpm_tier="High",
                monetization_strategy="Ads",
                shared_architecture="Static HTML",
                internal_linking_strategy="Cross links",
                tools=[
                    BlueprintToolPlan(
                        keyword="jwt token tester",
                        tool_name="JWT Token Tester",
                        url_slug="/jwt-token-tester",
                        page_title="JWT Token Tester",
                        execution_type="Client-Side",
                        mvp_scope="Decode JWT",
                        differentiator="Forum #1",
                    )
                ],
            )
        ],
        recommended_build_order=["jwt token tester"],
    )
    step4_client = MagicMock()
    step4_client.models.generate_content.side_effect = [
        rpd_err,
        SimpleNamespace(parsed=bp, text=bp.model_dump_json()),
    ]
    with patch("utils.llm.time.sleep"):
        res4 = run_cluster_and_export(
            input_path=audited_path,
            csv_output_path=csv_path,
            blueprint_output_path=md_path,
            cache_dir=cache_dir,
            gemini_api_key="test-gemini",
            genai_client_factory=lambda _k: step4_client,
            gkp_data={"jwt token tester": {"monthly_searches": 600, "cpc": 1.5}},
        )
    assert res4["blueprint_model"] == config.GEMINI_FALLBACK_MODELS[0]
    bp_cache_payload = json.loads(next((cache_dir / "blueprint").glob("*.json")).read_text(encoding="utf-8"))
    assert bp_cache_payload["metadata"]["model"] == config.GEMINI_FALLBACK_MODELS[0]

    res4_cached = run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        cache_dir=cache_dir,
        gemini_api_key="test-gemini",
        genai_client_factory=lambda _k: step4_client,
        gkp_data={"jwt token tester": {"monthly_searches": 600, "cpc": 1.5}},
    )
    assert res4_cached["blueprint_cache_hit"] is True
    assert res4_cached["blueprint_model"] == config.GEMINI_FALLBACK_MODELS[0]


def test_gkp_csv_import_and_candidate_verdict_ceiling(tmp_path: Path) -> None:
    """Item 7: GKP CSV import (UTF-16LE TSV & UTF-8 CSV) gates BUILD; without it, max verdict is CANDIDATE."""
    from utils.keyword_planner import import_gkp_csv, load_gkp_metrics, parse_gkp_csv

    # 1) UTF-16LE tab-separated Google Keyword Planner export with 2 banner lines + range values
    tsv_path = tmp_path / "gkp_export.csv"
    tsv_text = (
        "Keyword Stats 2026-12-31 at 12:00:00\n"
        "2026-01-01 - 2026-12-31\n"
        "Keyword\tCurrency\tAvg. monthly searches\tCompetition\tTop of page bid (low range)\tTop of page bid (high range)\n"
        "json schema validator\tUSD\t1K - 10K\tLow\t$1.20\t$2.80\n"
        "tiny gkp tool\tUSD\t10 - 100\tLow\t$0.50\t$1.00\n"
        "ultra tiny gkp\tUSD\t< 10\tLow\t--\t--\n"
        "unknown trends gkp\tUSD\t1,500\tMedium\t$3.00\t$5.00\n"
    )
    tsv_path.write_bytes(tsv_text.encode("utf-16"))

    parsed = parse_gkp_csv(tsv_path)
    assert parsed["json schema validator"]["monthly_searches"] == 5500
    assert parsed["json schema validator"]["monthly_searches_is_range"] is True
    assert parsed["json schema validator"]["cpc"] == pytest.approx(2.0)
    assert parsed["tiny gkp tool"]["monthly_searches"] == 55
    assert parsed["ultra tiny gkp"]["monthly_searches"] == 5
    assert parsed["unknown trends gkp"]["monthly_searches"] == 1500
    assert parsed["unknown trends gkp"]["cpc"] == pytest.approx(4.0)

    # CLI --step gkp --gkp-csv imports into config.GKP_IMPORTED_PATH cleanly
    exit_code = cli.main(["--step", "gkp", "--gkp-csv", str(tsv_path)])
    assert exit_code == 0
    assert config.GKP_IMPORTED_PATH.exists()
    assert len(load_gkp_metrics()) == 4

    # 2) Ranking uses GKP when present, caps non-GKP keywords at CANDIDATE (never BUILD)
    opps = [
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "json schema validator",
            "industry": "dev_ai",
            "normalized_interest": 40.0,
            "cross_industry_interest": 40.0,
            "trend_slope": "growing",
            "audit": _make_v3_audit("json schema validator", verdict="BUILD").model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "no gkp candidate",
            "industry": "dev_ai",
            "normalized_interest": 90.0,
            "cross_industry_interest": 90.0,
            "trend_slope": "growing",
            "audit": _make_v3_audit("no gkp candidate", verdict="BUILD").model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "tiny gkp tool",
            "industry": "dev_ai",
            "normalized_interest": 80.0,
            "cross_industry_interest": 80.0,
            "trend_slope": "stable",
            "audit": _make_v3_audit("tiny gkp tool", verdict="BUILD").model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "unknown trends gkp",
            "industry": "dev_ai",
            "normalized_interest": None,
            "cross_industry_interest": None,
            "demand_status": "unknown",
            "trend_slope": "unknown",
            "audit": _make_v3_audit("unknown trends gkp", verdict="BUILD").model_dump(),
        },
    ]

    df = rank_opportunities_dataframe(opps)
    by_kw = df.set_index("keyword").to_dict(orient="index")
    assert by_kw["json schema validator"]["verdict"] == "BUILD"
    assert by_kw["json schema validator"]["monthly_searches"] == 5500
    assert by_kw["json schema validator"]["cpc"] == pytest.approx(2.0)
    assert by_kw["json schema validator"]["demand_source"] == "gkp_range"

    # Without GKP monthly searches, max verdict is CANDIDATE (never BUILD!)
    assert by_kw["no gkp candidate"]["verdict"] == "CANDIDATE"
    assert by_kw["no gkp candidate"]["demand_source"] == "google_trends"

    # GKP monthly searches < MIN_BUILD_MONTHLY_SEARCHES forces LOW_DEMAND even when Trends was 80
    assert by_kw["tiny gkp tool"]["verdict"] == "LOW_DEMAND"

    # GKP monthly searches >= MIN_BUILD_MONTHLY_SEARCHES promotes even if Trends was unknown
    assert by_kw["unknown trends gkp"]["verdict"] == "BUILD"
    assert by_kw["unknown trends gkp"]["demand_source"] == "google_keyword_planner"

    # Also test plain UTF-8 comma-separated CSV import
    utf8_csv = tmp_path / "clean.csv"
    utf8_csv.write_text("Keyword,Monthly Searches,CPC\ncron generator,3200,$1.75\n", encoding="utf-8")
    imported = import_gkp_csv(utf8_csv, output_path=tmp_path / "gkp_merged.json")
    assert imported["keywords"]["cron generator"]["monthly_searches"] == 3200
    assert imported["keywords"]["cron generator"]["cpc"] == pytest.approx(1.75)


def test_cpc_value_scoring_and_assumed_zero_points() -> None:
    """Item 8: Real CPC earns 0..5 value points; missing CPC shows 'assumed' and earns 0 points."""
    base_audit = _make_v3_audit("tool", verdict="BUILD", categories=["forum", "article"]).model_dump()
    opps = [
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "high cpc fintech tool",
            "industry": "fintech_freelance",
            "monthly_searches": 1000,
            "cpc": 5.0,
            "trend_slope": "stable",
            "audit": base_audit,
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "no cpc fintech tool",
            "industry": "fintech_freelance",
            "monthly_searches": 1000,
            "trend_slope": "stable",
            "audit": base_audit,
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "no cpc audio tool",
            "industry": "audio_video",
            "monthly_searches": 1000,
            "trend_slope": "stable",
            "audit": base_audit,
        },
    ]
    df = rank_opportunities_dataframe(opps)
    by_kw = df.set_index("keyword").to_dict(orient="index")

    assert by_kw["high cpc fintech tool"]["value_source"] == "google_keyword_planner_cpc"
    assert "CPC $5.00" in by_kw["high cpc fintech tool"]["estimated_rpm_tier"]
    assert by_kw["no cpc fintech tool"]["value_source"] == "assumed"
    assert by_kw["no cpc fintech tool"]["estimated_rpm_tier"] == "assumed"
    assert by_kw["no cpc audio tool"]["estimated_rpm_tier"] == "assumed"
    # High-RPM industry without CPC must NOT outscore Low-RPM industry without CPC!
    assert by_kw["no cpc fintech tool"]["composite_score"] == by_kw["no cpc audio tool"]["composite_score"]
    # Real $5 CPC adds exactly 5.0 points over assumed (0 points) for identical competition/demand/trend.
    assert by_kw["high cpc fintech tool"]["composite_score"] - by_kw["no cpc fintech tool"]["composite_score"] == pytest.approx(5.0)


def test_verdict_calculated_strictly_in_python() -> None:
    """Item 9: AI only classifies signals; Python ignores any stale/injected AI verdict."""
    from pipeline.step3_serp_audit import SerpAIClassification, apply_audit_guardrails

    assert "verdict" not in SerpAIClassification.model_fields

    # Even if a legacy/mocked audit says verdict="SKIP" while signals are clean, Python awards CANDIDATE / BUILD.
    clean_signals_wrong_ai_verdict = {
        "keyword": "cron expression tester",
        "has_clear_tool_intent": True,
        "is_navigational": False,
        "google_widget_blocks_clicks": False,
        "answered_by_one_line_fact": False,
        "result_classifications": [{"position": 1, "domain": "forum.example", "category": "forum"}],
        "weakness_reasons": ["Forum ranks #1"],
        "execution_type": "Client-Side",
        "verdict": "SKIP",
    }
    df = rank_opportunities_dataframe(
        [
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": "cron expression tester",
                "industry": "dev_ai",
                "monthly_searches": 1200,
                "normalized_interest": 30.0,
                "cross_industry_interest": 30.0,
                "trend_slope": "stable",
                "audit": clean_signals_wrong_ai_verdict,
            },
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": "cron expression builder",
                "industry": "dev_ai",
                "normalized_interest": 30.0,
                "cross_industry_interest": 30.0,
                "trend_slope": "stable",
                "audit": {**clean_signals_wrong_ai_verdict, "keyword": "cron expression builder"},
            },
        ]
    )
    verdicts = dict(zip(df["keyword"], df["verdict"]))
    assert verdicts["cron expression tester"] == "BUILD"
    assert verdicts["cron expression builder"] == "CANDIDATE"

    ai_obj = SerpAIClassification(
        keyword="cron expression tester",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        result_classifications=[SerpResultClassification(position=1, domain="forum.example", category="forum")],
        weakness_reasons=["Forum #1"],
        execution_type="Client-Side",
    )
    assert apply_audit_guardrails(ai_obj, "cron expression tester").verdict == "CANDIDATE"
    assert apply_audit_guardrails(ai_obj, "cron expression tester", monthly_searches=500).verdict == "BUILD"


def test_verdict_consistency_check_flags_both_on_4_of_5_shared_urls() -> None:
    """Item 10: Sharing >=4 of top 5 URLs with different verdicts flags BOTH keywords with the reason."""
    shared_4 = [
        {"position": 1, "link": "https://llmtokencounter.com/", "domain": "llmtokencounter.com"},
        {"position": 2, "link": "https://llm-calculator.com/", "domain": "llm-calculator.com"},
        {"position": 3, "link": "https://platform.openai.com/tokenizer", "domain": "platform.openai.com"},
        {"position": 4, "link": "https://openreplay.com/tools/llm-token-counter/", "domain": "openreplay.com"},
    ]
    opp_check = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "keyword": "llm token check",
        "industry": "dev_ai",
        "monthly_searches": 800,
        "normalized_interest": 10.0,
        "cross_industry_interest": 10.0,
        "trend_slope": "growing",
        "organic_results": [*shared_4, {"position": 5, "link": "https://token-calculator.net/", "domain": "token-calculator.net"}],
        "audit": _make_v3_audit(
            "llm token check",
            verdict="BUILD",
            categories=["forum", "article", "official_page", "article", "small_site_tool"],
        ).model_dump(),
    }
    opp_counter = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "keyword": "llm token counter",
        "industry": "dev_ai",
        "monthly_searches": 1200,
        "normalized_interest": 10.0,
        "cross_industry_interest": 10.0,
        "trend_slope": "growing",
        "organic_results": [*shared_4, {"position": 5, "link": "https://benchlm.ai/tools/token-counter", "domain": "benchlm.ai"}],
        "audit": {
            **_make_v3_audit("llm token counter", verdict="SKIP", has_clear_tool_intent=False).model_dump(),
            "result_classifications": [
                {"position": 1, "domain": "llmtokencounter.com", "category": "small_site_tool"},
                {"position": 2, "domain": "platform.openai.com", "category": "official_page"},
                {"position": 3, "domain": "llm-calculator.com", "category": "small_site_tool"},
                {"position": 4, "domain": "openreplay.com", "category": "article"},
                {"position": 5, "domain": "benchlm.ai", "category": "small_site_tool"},
            ],
        },
    }

    df = rank_opportunities_dataframe([opp_check, opp_counter])
    by_kw = df.set_index("keyword").to_dict(orient="index")
    assert set(by_kw.keys()) == {"llm token check", "llm token counter"}
    assert by_kw["llm token check"]["verdict"] == "BUILD"
    assert by_kw["llm token counter"]["verdict"] == "SKIP"
    assert by_kw["llm token check"]["needs_review"] is True
    assert by_kw["llm token counter"]["needs_review"] is True
    assert "4/5 top URLs" in by_kw["llm token check"]["review_reason"]
    assert "llm token counter" in by_kw["llm token check"]["review_reason"]
    assert "4/5 top URLs" in by_kw["llm token counter"]["review_reason"]
    assert "llm token check" in by_kw["llm token counter"]["review_reason"]

    # When both share >=4/5 URLs AND agree on verdict, they merge cleanly without a mismatch flag.
    opp_counter_same = {**opp_counter, "audit": opp_check["audit"]}
    df_same = rank_opportunities_dataframe([opp_check, opp_counter_same])
    assert len(df_same) == 1
    assert "Inconsistent verdict" not in df_same.loc[0, "review_reason"]

    # Non-EMD shared URLs agreeing on verdict have needs_review=False.
    non_emd_urls = [
        {"position": i, "link": f"https://generic{i}.example/page", "domain": f"generic{i}.example"}
        for i in range(1, 6)
    ]
    df_clean = rank_opportunities_dataframe(
        [
            {**opp_check, "organic_results": non_emd_urls},
            {**opp_counter_same, "organic_results": non_emd_urls},
        ]
    )
    assert len(df_clean) == 1
    assert bool(df_clean.loc[0, "needs_review"]) is False
    assert df_clean.loc[0, "review_reason"] == ""


def test_general_brand_concentration_and_exact_match_review_without_hardcoding() -> None:
    """Item 11: Handle brand dominance (>=3/5), EMD review flagging, and authority SERPs without hardcoding."""
    assert not hasattr(config, "NAVIGATIONAL_FORCE_SKIP")

    def _serp_opp(kw: str, classes: list[tuple[str, str]]) -> dict:
        return {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": kw,
            "industry": "fintech_freelance",
            "monthly_searches": 1000,
            "normalized_interest": 30.0,
            "cross_industry_interest": 30.0,
            "trend_slope": "stable",
            "top_domains": [dom for dom, _ in classes],
            "organic_results": [
                {"position": idx, "domain": dom, "link": f"https://{dom}/p{idx}"}
                for idx, (dom, _) in enumerate(classes, start=1)
            ],
            "audit": {
                "keyword": kw,
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": [
                    {"position": idx, "domain": dom, "category": cat}
                    for idx, (dom, cat) in enumerate(classes, start=1)
                ],
                "weakness_reasons": [],
                "execution_type": "Client-Side",
            },
        }

    # 1) "wise price calculator": wise.com holds 4 of top 5 -> skipped by general root-domain rule (>=3/5)
    opp_wise = _serp_opp(
        "wise price calculator",
        [
            ("wise.com", "official_page"),
            ("wise.com", "small_site_tool"),
            ("wise.com", "article"),
            ("wise.com", "official_page"),
            ("br.lk", "small_site_tool"),
        ],
    )
    # 2) "rent vs buy calculator nyt": authority domain strength -> competition < 3.5 -> skipped without hardcoding
    opp_nyt = _serp_opp(
        "rent vs buy calculator nyt",
        [
            ("www.nytimes.com", "small_site_tool"),
            ("www.reddit.com", "forum"),
            ("www.nerdwallet.com", "small_site_tool"),
            ("www.nytimes.com", "article"),
            ("www.calculator.net", "small_site_tool"),
        ],
    )
    # 3) "cargo planner": exact-match domain cargo-planner.com -> flagged for review, NOT auto-skipped
    opp_cargo = _serp_opp(
        "cargo planner",
        [
            ("cargo-planner.com", "small_site_tool"),
            ("www.pier2pier.com", "small_site_tool"),
            ("www.capterra.com", "other"),
            ("www.cargoespi.com", "small_site_tool"),
            ("loggy.pl", "article"),
        ],
    )

    df = rank_opportunities_dataframe([opp_wise, opp_nyt, opp_cargo])
    by_kw = df.set_index("keyword").to_dict(orient="index")

    assert by_kw["wise price calculator"]["verdict"] == "SKIP"
    assert by_kw["wise price calculator"]["is_navigational"] is True
    assert "wise.com" in by_kw["wise price calculator"]["weakness_reasons"]

    assert by_kw["rent vs buy calculator nyt"]["verdict"] == "SKIP"

    # Exact-match domain flags for review without auto-skipping!
    assert by_kw["cargo planner"]["verdict"] == "BUILD"
    assert by_kw["cargo planner"]["needs_review"] is True
    assert "cargo-planner.com" in by_kw["cargo planner"]["review_reason"]


def test_serper_ai_overview_detection_and_zero_answer_box_warning(tmp_path: Path) -> None:
    """Item 12: Record Serper AI Overview as yes/no/unknown and warn if whole run finds 0 answer boxes."""
    assert extract_serp_summary({"aiOverview": {"text": "Summary"}, "organic": []})["has_ai_overview"] == "yes"
    assert extract_serp_summary({"ai_overview": None, "organic": []})["has_ai_overview"] == "no"
    assert extract_serp_summary({"aiOverview": {}, "organic": []})["has_ai_overview"] == "no"
    assert extract_serp_summary({"organic": []})["has_ai_overview"] == "unknown"

    trend_path = tmp_path / "2_trends.json"
    out_path = tmp_path / "3_audited.json"
    wave2_path = tmp_path / "3b_wave2.json"
    trend_path.write_text(
        json.dumps(
            {
                "candidates": [
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "kw yes aio", "industry": "dev_ai", "normalized_interest": 20.0, "cross_industry_interest": 20.0},
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "kw no aio", "industry": "dev_ai", "normalized_interest": 20.0, "cross_industry_interest": 20.0},
                    {"schema_version": config.DATA_SCHEMA_VERSION, "keyword": "kw unknown aio", "industry": "dev_ai", "normalized_interest": 20.0, "cross_industry_interest": 20.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        MagicMock(json=lambda: {"aiOverview": {"text": "AI answer"}, "organic": [{"position": 1, "link": "https://a.example/1"}]}),
        MagicMock(json=lambda: {"aiOverview": None, "organic": [{"position": 1, "link": "https://b.example/1"}]}),
        MagicMock(json=lambda: {"organic": [{"position": 1, "link": "https://c.example/1"}]}),
    ]
    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = lambda *, model, contents, config: SimpleNamespace(
        parsed=_make_v3_audit(contents.split("Target keyword: ")[1].splitlines()[0].strip(), verdict="BUILD"),
        text=_make_v3_audit(contents.split("Target keyword: ")[1].splitlines()[0].strip(), verdict="BUILD").model_dump_json(),
    )

    with pytest.warns(UserWarning, match="Zero answer boxes"):
        res_warn = run_serp_audit(
            input_path=trend_path,
            output_path=out_path,
            wave2_output_path=wave2_path,
            cache_dir=tmp_path / "cache1",
            serper_api_key="test-key",
            gemini_api_key="test-key",
            session=mock_session,
            genai_client_factory=lambda _k: mock_genai,
            gemini_delay_sec=0.0,
        )
    assert res_warn["answer_box_count"] == 0
    assert res_warn["answer_box_warning"] is True
    assert res_warn["ai_overview_yes_count"] == 1

    df = rank_opportunities_dataframe(res_warn["opportunities"])
    aio_by_kw = dict(zip(df["keyword"], df["has_ai_overview"]))
    assert aio_by_kw == {"kw yes aio": "yes", "kw no aio": "no", "kw unknown aio": "unknown"}

    # When at least one answerBox is found, no warning is triggered.
    mock_session2 = MagicMock()
    mock_session2.post.side_effect = [
        MagicMock(json=lambda: {"answerBox": {"answer": "42"}, "organic": [{"position": 1, "link": "https://a.example/1"}]}),
        MagicMock(json=lambda: {"organic": [{"position": 1, "link": "https://b.example/1"}]}),
        MagicMock(json=lambda: {"organic": [{"position": 1, "link": "https://c.example/1"}]}),
    ]
    res_ok = run_serp_audit(
        input_path=trend_path,
        output_path=tmp_path / "3_ok.json",
        wave2_output_path=tmp_path / "3b_ok.json",
        cache_dir=tmp_path / "cache2",
        serper_api_key="test-key",
        gemini_api_key="test-key",
        session=mock_session2,
        genai_client_factory=lambda _k: mock_genai,
        gemini_delay_sec=0.0,
    )
    assert res_ok["answer_box_count"] == 1
    assert res_ok["answer_box_warning"] is False


def test_sitemap_miner_shares_domain_limit_fairly_across_industries() -> None:
    """Item 13: MAX_SITEMAP_DOMAINS is shared round-robin across industries so early ones don't starve later ones."""
    from collections import Counter

    opps = []
    for ind in ("dev_ai", "infra_dns", "fintech_freelance", "trades_diy", "audio_video"):
        opps.append(
            {
                "keyword": f"{ind} seed tool",
                "industry": ind,
                "top_domains": [f"{ind}-site{i}.example" for i in range(1, 15)],
                "audit": {"verdict": "CANDIDATE"},
            }
        )

    selected, skipped = collect_sitemap_candidate_domains(opps, industry="all", max_domains=25)
    assert skipped == 0
    assert len(selected) == 25
    counts = Counter(item["industry"] for item in selected)
    assert dict(counts) == {
        "dev_ai": 5,
        "infra_dns": 5,
        "fintech_freelance": 5,
        "trades_diy": 5,
        "audio_video": 5,
    }


def test_step3_candidate_selection_mixes_high_medium_and_long_tail_demand() -> None:
    """Item 14: Step 3 selects across high, medium, and long-tail demand instead of only top 25."""
    from pipeline.step3_serp_audit import select_candidates_per_industry

    # 90 keywords ranked descending from 90.0 down to 1.0
    candidates = [
        {
            "keyword": f"kw-{i:02d}",
            "industry": "dev_ai",
            "cross_industry_interest": float(91 - i),
            "normalized_interest": float(91 - i),
        }
        for i in range(1, 91)
    ]

    selected = select_candidates_per_industry(candidates, industry="dev_ai", max_per_industry=25)
    assert len(selected) == 25
    demands = [item["cross_industry_interest"] for item in selected]
    high_hits = [d for d in demands if d > 60.0]
    medium_hits = [d for d in demands if 30.0 < d <= 60.0]
    long_tail_hits = [d for d in demands if d <= 30.0]
    assert len(high_hits) >= 7
    assert len(medium_hits) >= 7
    assert len(long_tail_hits) >= 7
    # Ensure deep long-tail (not just top 25) is represented
    assert min(demands) <= 10.0


def test_empty_seeds_reported_and_locale_configurable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Item 15: Report seeds that return nothing and support configurable country/language (default us/en)."""
    assert config.resolve_locale() == {"gl": "us", "hl": "en", "trends_geo": "US", "trends_hl": "en-US"}
    assert config.resolve_locale("gb", "en") == {"gl": "gb", "hl": "en", "trends_geo": "GB", "trends_hl": "en-GB"}
    assert config.resolve_locale("de", "de") == {"gl": "de", "hl": "de", "trends_geo": "DE", "trends_hl": "de-DE"}

    mock_session = MagicMock()
    mock_session.get.side_effect = [
        MagicMock(text='<toplevel><CompleteSuggestion><suggestion data="good tool online"/></CompleteSuggestion></toplevel>'),
        MagicMock(text="<toplevel/>"),
    ]
    res = run_harvest(
        output_path=tmp_path / "1_raw.json",
        cache_dir=tmp_path / "cache",
        industry="dev_ai",
        seeds=["good tool", "dead seed"],
        modifiers=["online"],
        session=mock_session,
        delay_sec=0.0,
        gl="gb",
        hl="en",
    )
    assert res["gl"] == "gb"
    assert res["hl"] == "en"
    assert res["empty_seed_count"] == 1
    assert res["empty_seeds"][0]["seed"] == "dead seed"
    assert res["empty_seeds"][0]["reason"] == "no_suggestions"
    assert mock_session.get.call_args_list[0].kwargs["params"]["gl"] == "gb"
    assert mock_session.get.call_args_list[0].kwargs["params"]["hl"] == "en"

    # CLI flags --country / --language pass locale across dry-run & Serper requests.
    with (
        patch("requests.Session.get", side_effect=AssertionError("No GET")),
        patch("requests.Session.post", side_effect=AssertionError("No POST")),
    ):
        rc = cli.main(["--step", "1", "--country", "ca", "--language", "fr", "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "locale=ca/fr" in captured.out


def test_pytrends_clear_failure_message_and_csv_trends_backup_provider(tmp_path: Path) -> None:
    """Broken archived pytrends errors raise a clear actionable message and CSV backup works offline."""
    from utils.trends_provider import CsvTrendsProvider, PytrendsProvider, TrendsProviderError

    # 1) Direct PytrendsProvider wraps non-429 upstream breakages with clear --trends-csv guidance.
    class BrokenTrendReq:
        def build_payload(self, kw_list, timeframe, geo):
            del kw_list, timeframe, geo

        def interest_over_time(self):
            raise KeyError("default")

    provider = PytrendsProvider()
    with patch("utils.trends_provider.TrendReq", return_value=BrokenTrendReq()):
        with pytest.raises(TrendsProviderError, match="pytrends is archived") as exc_info:
            provider.fetch_interest_over_time(["dns lookup"], "today 5-y", "US")
        assert "--trends-csv" in str(exc_info.value)

    # 2) Step 2 surfaces TrendsProviderError from broken TrendReq without masking or crashing silently.
    raw_path = config.RAW_KEYWORDS_PATH
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps(
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keywords": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "dmarc record checker",
                        "industry": "infra_dns",
                        "seed": "dmarc",
                        "modifier": "checker",
                    },
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": "missing niche tool",
                        "industry": "infra_dns",
                        "seed": "dmarc",
                        "modifier": "tool",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TrendsProviderError, match="pytrends is archived"):
        run_trends_filter(
            input_path=raw_path,
            industry="infra_dns",
            trendreq_factory=BrokenTrendReq,
            delay_sec=0,
        )

    # 3) CsvTrendsProvider parses Google Trends multiTimeline.csv (preamble, region suffix, <1 -> 0.5).
    csv_path = tmp_path / "multiTimeline.csv"
    lines = ["Category: All categories", "", "Week,dns lookup: (United States),dmarc record checker: (United States),tiny query: (United States)"]
    for week_idx in range(110):
        # First 52 weeks vs recent 52 weeks: dmarc record checker grows cleanly
        checker_val = 20 if week_idx < 58 else 40
        lines.append(f"2024-01-{week_idx + 1:02d},60,{checker_val},<1")
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    csv_provider = CsvTrendsProvider.from_csv(csv_path)
    series_map, is_empty = csv_provider.fetch_interest_over_time(
        ["dmarc record checker", "tiny query", "dns lookup"], "today 5-y", "US"
    )
    assert is_empty is False
    assert len(series_map["dmarc record checker"]) == 110
    assert series_map["tiny query"][0] == pytest.approx(0.5)

    # 4) CLI --step 2 --trends-csv works completely offline even when pytrends would crash.
    with patch("utils.trends_provider.TrendReq", side_effect=AssertionError("Must not touch pytrends")):
        rc = cli.main(["--step", "2", "--industry", "infra_dns", "--trends-csv", str(csv_path)])
    assert rc == 0

    saved = json.loads(config.TREND_FILTERED_PATH.read_text(encoding="utf-8"))
    assert saved["trends_provider"] == "trends_csv"
    by_kw = {c["keyword"]: c for c in saved["candidates"]}
    assert by_kw["dmarc record checker"]["demand_status"] == "measured"
    assert by_kw["dmarc record checker"]["demand_source"] == "trends_csv"
    assert by_kw["dmarc record checker"]["trend_slope"] == "growing"
    assert by_kw["dmarc record checker"]["normalized_interest"] > 0
    assert by_kw["missing niche tool"]["demand_status"] == "unknown"
    assert by_kw["missing niche tool"]["demand_source"] == "unknown"
    assert by_kw["missing niche tool"]["normalized_interest"] is None


def test_output_csv_breakdown_sources_confidence_reason_and_done_when(tmp_path: Path) -> None:
    """Verify full CSV breakdown columns, per-metric data sources, confidence levels, reasons, and DONE WHEN rules."""
    import csv

    from pipeline.step4_cluster_export import SiteBlueprint

    shared_top5 = [
        {"position": 1, "domain": "tokenA.io", "url": "https://tokena.io/check"},
        {"position": 2, "domain": "reddit.com", "url": "https://reddit.com/r/llm/1"},
        {"position": 3, "domain": "tokenB.dev", "url": "https://tokenb.dev/count"},
        {"position": 4, "domain": "forum.ai", "url": "https://forum.ai/t/tokens"},
        {"position": 5, "domain": "medium.com", "url": "https://medium.com/llm-tokens"},
    ]
    weak_classes = [
        {"position": 1, "domain": "tokenA.io", "category": "small_site_tool"},
        {"position": 2, "domain": "reddit.com", "category": "forum"},
        {"position": 3, "domain": "tokenB.dev", "category": "small_site_tool"},
        {"position": 4, "domain": "forum.ai", "category": "forum"},
        {"position": 5, "domain": "medium.com", "category": "article"},
    ]
    strong_classes = [
        {"position": 1, "domain": "github.com", "category": "small_site_tool"},
        {"position": 2, "domain": "investopedia.com", "category": "article"},
        {"position": 3, "domain": "irs.gov", "category": "official_page"},
        {"position": 4, "domain": "nytimes.com", "category": "article"},
        {"position": 5, "domain": "wise.com", "category": "big_site_tool"},
    ]

    opportunities = [
        # 1) Full GKP exact BUILD + merged duplicate variant -> high confidence
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "json diff checker",
            "industry": "dev_ai",
            "normalized_interest": 40.0,
            "cross_industry_interest": 40.0,
            "avg_interest": 40.0,
            "peak_interest": 65.0,
            "trend_slope": "growing",
            "trend_slope_value": 0.22,
            "demand_status": "measured",
            "organic_results": [
                {"position": i, "domain": f"tool{i}.io", "url": f"https://tool{i}.io/json-diff"}
                for i in range(1, 6)
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["2 forums and weak niche tools"],
                "execution_type": "Client-Side JS",
            },
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "json diff checkers",
            "industry": "dev_ai",
            "normalized_interest": 35.0,
            "cross_industry_interest": 35.0,
            "avg_interest": 35.0,
            "peak_interest": 50.0,
            "trend_slope": "growing",
            "trend_slope_value": 0.20,
            "demand_status": "measured",
            "organic_results": [
                {"position": i, "domain": f"tool{i}.io", "url": f"https://tool{i}.io/json-diff"}
                for i in range(1, 6)
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["2 forums and weak niche tools"],
                "execution_type": "Client-Side JS",
            },
        },
        # 2) Trends CSV only -> CANDIDATE, medium confidence, demand_source == trends_csv
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "cron expression tester",
            "industry": "dev_ai",
            "normalized_interest": 45.0,
            "cross_industry_interest": 45.0,
            "avg_interest": 45.0,
            "peak_interest": 70.0,
            "trend_slope": "stable",
            "trend_slope_value": 0.02,
            "demand_status": "measured",
            "demand_source": "trends_csv",
            "organic_results": [
                {"position": i, "domain": f"cron{i}.dev", "url": f"https://cron{i}.dev/"}
                for i in range(1, 6)
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["Forums outranking weak tools"],
                "execution_type": "Client-Side JS",
            },
        },
        # 3) Near-zero / unreliable demand -> UNKNOWN_DEMAND, low confidence
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "micro benchmark unreliable tool",
            "industry": "dev_ai",
            "normalized_interest": None,
            "cross_industry_interest": None,
            "avg_interest": None,
            "peak_interest": 0.0,
            "trend_slope": "unknown",
            "demand_status": "unknown",
            "organic_results": [
                {"position": i, "domain": f"tiny{i}.dev", "url": f"https://tiny{i}.dev/"}
                for i in range(1, 6)
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["Weak SERP"],
                "execution_type": "Client-Side JS",
            },
        },
        # 4) Pair sharing 4/5 URLs with opposite verdicts -> both flagged needs_review, low confidence
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "llm token check",
            "industry": "dev_ai",
            "normalized_interest": 30.0,
            "cross_industry_interest": 30.0,
            "avg_interest": 30.0,
            "peak_interest": 40.0,
            "trend_slope": "stable",
            "demand_status": "measured",
            "organic_results": shared_top5,
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["Weak SERP"],
                "execution_type": "Client-Side JS",
            },
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "llm token counter",
            "industry": "dev_ai",
            "normalized_interest": 30.0,
            "cross_industry_interest": 30.0,
            "avg_interest": 30.0,
            "peak_interest": 40.0,
            "trend_slope": "stable",
            "demand_status": "measured",
            "organic_results": shared_top5,
            "audit": {
                "has_clear_tool_intent": False,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": strong_classes,
                "weakness_reasons": ["Unclear intent"],
                "execution_type": "Client-Side JS",
            },
        },
        # 5) cargo planner (EMD), wise price calculator (domain concentration), rent vs buy calculator nyt (domain conc + authority floor)
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "cargo planner",
            "industry": "ecommerce_shipping",
            "normalized_interest": 50.0,
            "cross_industry_interest": 50.0,
            "avg_interest": 50.0,
            "peak_interest": 80.0,
            "trend_slope": "stable",
            "demand_status": "measured",
            "organic_results": [
                {"position": 1, "domain": "cargoplanner.com", "url": "https://cargoplanner.com/"},
                {"position": 2, "domain": "reddit.com", "url": "https://reddit.com/r/logistics"},
                {"position": 3, "domain": "quora.com", "url": "https://quora.com/cargo"},
                {"position": 4, "domain": "blog.dev", "url": "https://blog.dev/cargo"},
                {"position": 5, "domain": "tools.io", "url": "https://tools.io/load"},
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["Weak SERP"],
                "execution_type": "Client-Side JS",
            },
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "wise price calculator",
            "industry": "fintech_freelance",
            "normalized_interest": 50.0,
            "cross_industry_interest": 50.0,
            "avg_interest": 50.0,
            "peak_interest": 80.0,
            "trend_slope": "stable",
            "demand_status": "measured",
            "organic_results": [
                {"position": 1, "domain": "wise.com", "url": "https://wise.com/us/pricing"},
                {"position": 2, "domain": "wise.com", "url": "https://wise.com/gb/pricing"},
                {"position": 3, "domain": "wise.com", "url": "https://wise.com/help/fees"},
                {"position": 4, "domain": "nerdwallet.com", "url": "https://nerdwallet.com/wise"},
                {"position": 5, "domain": "finder.com", "url": "https://finder.com/wise"},
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["Weak SERP"],
                "execution_type": "Client-Side JS",
            },
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "rent vs buy calculator nyt",
            "industry": "realestate_finance",
            "normalized_interest": 60.0,
            "cross_industry_interest": 60.0,
            "avg_interest": 60.0,
            "peak_interest": 85.0,
            "trend_slope": "stable",
            "demand_status": "measured",
            "organic_results": [
                {"position": 1, "domain": "nytimes.com", "url": "https://nytimes.com/interactive/rent-buy"},
                {"position": 2, "domain": "nytimes.com", "url": "https://nytimes.com/guides/renting"},
                {"position": 3, "domain": "nytimes.com", "url": "https://nytimes.com/mortgage"},
                {"position": 4, "domain": "nerdwallet.com", "url": "https://nerdwallet.com/rent-buy"},
                {"position": 5, "domain": "realtor.com", "url": "https://realtor.com/calc"},
            ],
            "audit": {
                "has_clear_tool_intent": True,
                "is_navigational": False,
                "google_widget_blocks_clicks": False,
                "answered_by_one_line_fact": False,
                "result_classifications": weak_classes,
                "weakness_reasons": ["Weak SERP"],
                "execution_type": "Client-Side JS",
            },
        },
    ]

    in_path = tmp_path / "audited.json"
    csv_path = tmp_path / "winning_tools.csv"
    md_path = tmp_path / "blueprint.md"
    in_path.write_text(
        json.dumps({"schema_version": config.DATA_SCHEMA_VERSION, "opportunities": opportunities}),
        encoding="utf-8",
    )

    gkp_data = {
        "json diff checker": {"monthly_searches": 2400, "monthly_searches_is_range": False, "cpc": 2.5},
        "json diff checkers": {"monthly_searches": 2400, "monthly_searches_is_range": False, "cpc": 2.5},
        "llm token check": {"monthly_searches": 1200, "monthly_searches_is_range": False, "cpc": 3.0},
        "llm token counter": {"monthly_searches": 1200, "monthly_searches_is_range": False, "cpc": 3.0},
    }

    fake_bp = SiteBlueprint(
        executive_summary="Start with json diff checker.",
        top_recommended_hub="Dev Tools",
        recommended_build_order=["json diff checker"],
        clusters=[],
    )
    with patch("pipeline.step4_cluster_export.generate_site_blueprint", return_value=(fake_bp, False)):
        res = run_cluster_and_export(
            input_path=in_path,
            csv_output_path=csv_path,
            blueprint_output_path=md_path,
            gkp_data=gkp_data,
        )

    assert res["total_unknown_demand"] == 1
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    expected_cols = {
        "verdict",
        "comp_points",
        "demand_points",
        "trend_points",
        "value_points",
        "composite_score",
        "comp_source",
        "demand_source",
        "trend_source",
        "value_source",
        "confidence",
        "reason",
        "variants",
    }
    assert expected_cols.issubset(rows[0].keys())

    by_kw = {r["keyword"]: r for r in rows}

    # Check JSON diff merge + high confidence + exact breakdown sum
    jrow = by_kw["json diff checker"]
    assert "json diff checkers" not in by_kw
    assert "json diff checkers" in jrow["variants"]
    assert jrow["verdict"] == "BUILD"
    assert jrow["confidence"] == "high"
    assert jrow["comp_source"] == "gemini_serp_classification_and_domain_rules"
    assert jrow["demand_source"] == "google_keyword_planner"
    assert jrow["trend_source"] == "google_trends_52w"
    assert jrow["value_source"] == "google_keyword_planner_cpc"
    total_pts = (
        float(jrow["comp_points"])
        + float(jrow["demand_points"])
        + float(jrow["trend_points"])
        + float(jrow["value_points"])
    )
    assert total_pts == pytest.approx(float(jrow["composite_score"]), abs=0.02)
    assert "\n" not in jrow["reason"] and jrow["reason"].startswith("BUILD:")

    # Trends CSV candidate -> CANDIDATE, medium confidence, demand_source == trends_csv
    crow = by_kw["cron expression tester"]
    assert crow["verdict"] == "CANDIDATE"
    assert crow["confidence"] == "medium"
    assert crow["demand_source"] == "trends_csv"
    assert crow["trend_source"] == "trends_csv_52w"
    assert crow["value_source"] == "assumed"
    assert float(crow["value_points"]) == 0.0

    # Near-zero/unreliable demand -> UNKNOWN_DEMAND, never BUILD, low confidence
    urow = by_kw["micro benchmark unreliable tool"]
    assert urow["verdict"] == "UNKNOWN_DEMAND"
    assert urow["confidence"] == "low"
    assert urow["demand_source"] == "unknown"

    # LLM token check vs counter -> opposite verdicts flagged for review on BOTH
    assert by_kw["llm token check"]["verdict"] != by_kw["llm token counter"]["verdict"]
    assert by_kw["llm token check"]["needs_review"] == "True"
    assert by_kw["llm token counter"]["needs_review"] == "True"
    assert by_kw["llm token check"]["confidence"] == "low"
    assert by_kw["llm token counter"]["confidence"] == "low"
    assert "REVIEW:" in by_kw["llm token check"]["reason"]

    # Non-hardcoded brand/EMD handling for all three required queries
    assert by_kw["cargo planner"]["needs_review"] == "True"
    assert by_kw["wise price calculator"]["verdict"] == "SKIP"
    assert by_kw["rent vs buy calculator nyt"]["verdict"] == "SKIP"


def test_step4_stops_without_writing_when_no_compatible_rows(tmp_path: Path) -> None:
    """Fix 1: Step 4 stops cleanly without creating or overwriting output when 0 compatible rows exist."""
    audited_path = config.AUDITED_OPPORTUNITIES_PATH
    csv_path = config.WINNING_TOOLS_CSV_PATH
    md_path = config.SITE_BLUEPRINT_MD_PATH
    audited_path.parent.mkdir(parents=True, exist_ok=True)
    audited_path.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "keyword": "unversioned legacy row",
                        "industry": "dev_ai",
                        "audit": {"keyword": "unversioned legacy row", "verdict": "BUILD"},
                    },
                    {
                        "schema_version": 1,
                        "keyword": "v1 row",
                        "industry": "dev_ai",
                        "audit": _make_v3_audit("v1 row", verdict="BUILD").model_dump(),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    mock_genai = MagicMock()
    res_new = run_cluster_and_export(
        input_path=audited_path,
        csv_output_path=csv_path,
        blueprint_output_path=md_path,
        gemini_api_key="test-key",
        genai_client_factory=lambda _k: mock_genai,
    )
    assert res_new["stopped"] is True
    assert res_new["stopped_reason"] == "no_compatible_rows"
    assert res_new["excluded_outdated_count"] == 2
    assert res_new["csv_path"] is None
    assert res_new["blueprint_path"] is None
    assert not csv_path.exists()
    assert not md_path.exists()
    mock_genai.models.generate_content.assert_not_called()

    # Pre-existing valid outputs must stay untouched if Step 4 finds 0 compatible rows.
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("keep,existing,csv\n1,2,3\n", encoding="utf-8")
    md_path.write_text("# Keep existing blueprint\n", encoding="utf-8")

    rc = cli.main(["--step", "4"])
    assert rc == 0
    assert csv_path.read_text(encoding="utf-8") == "keep,existing,csv\n1,2,3\n"
    assert md_path.read_text(encoding="utf-8") == "# Keep existing blueprint\n"


def test_serper_reuses_cached_5_result_serps_without_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 2: Step 3 reuses 5-result Serper caches (legacy string, structured num=5, old {q, gl}) forever."""
    from datetime import datetime, timedelta, timezone

    import utils.cache as cache_mod
    from pipeline.step3_serp_audit import SerpAIClassification

    old_now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: old_now)

    cache_dir = tmp_path / "cache"
    serp_cache = DiskCache(cache_dir, namespace="serper")

    serp_legacy = {
        "answerBox": {"answer": "42"},
        "organic": [{"position": i, "link": f"https://legacy{i}.example/tool"} for i in range(1, 6)],
    }
    serp_num5 = {
        "answerBox": {"answer": "42"},
        "organic": [{"position": i, "link": f"https://num5-{i}.example/tool"} for i in range(1, 6)],
    }
    serp_qgl = {
        "answerBox": {"answer": "42"},
        "organic": [{"position": i, "link": f"https://qgl-{i}.example/tool"} for i in range(1, 6)],
    }
    serp_cache.set("legacy five tool", serp_legacy, metadata={"gl": "us", "num": 5})
    serp_cache.set(
        {"q": "structured five tool", "gl": "us", "hl": "en", "num": 5},
        serp_num5,
        metadata={"gl": "us", "hl": "en", "num": 5},
    )
    serp_cache.set({"q": "old qgl five tool", "gl": "us"}, serp_qgl, metadata={"gl": "us"})

    # Jump 200 days forward -> far past previous 14d Serper TTL; must still hit!
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: old_now + timedelta(days=200))

    trend_path = tmp_path / "2_trends.json"
    trend_path.write_text(
        json.dumps(
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "candidates": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": kw,
                        "industry": "dev_ai",
                        "normalized_interest": 30.0,
                        "cross_industry_interest": 30.0,
                        "trend_slope": "stable",
                        "demand_status": "measured",
                    }
                    for kw in ("legacy five tool", "structured five tool", "old qgl five tool")
                ],
            }
        ),
        encoding="utf-8",
    )

    mock_session = MagicMock()
    mock_session.post.side_effect = AssertionError("Must reuse all 5-result Serper caches without network POST")

    ai_cls = SerpAIClassification(
        keyword="tool",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        execution_type="Client-Side",
        result_classifications=[],
        weakness_reasons=["Forum #1"],
    )
    mock_gemini = MagicMock()
    mock_gemini.models.generate_content.return_value = SimpleNamespace(parsed=ai_cls, text="")

    res = run_serp_audit(
        input_path=trend_path,
        output_path=tmp_path / "3_audited.json",
        wave2_output_path=tmp_path / "3b_wave2.json",
        cache_dir=cache_dir,
        serper_api_key="test-serper",
        gemini_api_key="test-gemini",
        session=mock_session,
        genai_client_factory=lambda _k: mock_gemini,
        gemini_delay_sec=0,
    )
    assert res["serper_cache_hits"] == 3
    assert res["serper_calls"] == 0
    assert res["audited_count"] == 3


def test_gemini_single_key_daily_quota_saves_progress_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 3: Remove multi-key rotation; save progress & stop cleanly on Gemini daily quota, then resume."""
    from pipeline.step3_serp_audit import SerpAIClassification

    # Verify cross-project key rotation helpers/file loading were removed from config.
    assert not hasattr(config, "get_gemini_api_keys")
    assert not hasattr(config, "API_KEYS_PATH")
    monkeypatch.setenv("GEMINI_API_KEY", "single-env-key")
    assert config.get_gemini_api_key() == "single-env-key"

    trend_path = config.TREND_FILTERED_PATH
    audited_path = config.AUDITED_OPPORTUNITIES_PATH
    wave2_path = config.WAVE2_RELATED_KEYWORDS_PATH
    trend_path.parent.mkdir(parents=True, exist_ok=True)
    trend_path.write_text(
        json.dumps(
            {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "candidates": [
                    {
                        "schema_version": config.DATA_SCHEMA_VERSION,
                        "keyword": kw,
                        "industry": "dev_ai",
                        "normalized_interest": 40.0,
                        "cross_industry_interest": 40.0,
                        "trend_slope": "stable",
                        "demand_status": "measured",
                    }
                    for kw in ("json diff tool", "jwt header tool", "cron check tool")
                ],
            }
        ),
        encoding="utf-8",
    )

    def _serper_resp(kw: str) -> dict:
        slug = kw.replace(" ", "-")
        return {
            "answerBox": {"answer": "ok"},
            "organic": [{"position": 1, "link": f"https://forum.example/{slug}", "title": kw}],
            "relatedSearches": [{"query": f"{kw} free"}],
        }

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        MagicMock(json=lambda: _serper_resp("json diff tool")),
        MagicMock(json=lambda: _serper_resp("jwt header tool")),
    ]

    ok_1 = SerpAIClassification(
        keyword="json diff tool",
        has_clear_tool_intent=True,
        is_navigational=False,
        google_widget_blocks_clicks=False,
        answered_by_one_line_fact=False,
        execution_type="Client-Side",
        result_classifications=[{"position": 1, "domain": "forum.example", "category": "forum"}],
        weakness_reasons=["Forum #1"],
    )
    rpd_err = RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel exceeded")

    # 1st audit succeeds; 2nd keyword exhausts all models' daily quota on single project key.
    mock_gemini_run1 = MagicMock()
    mock_gemini_run1.models.generate_content.side_effect = [
        SimpleNamespace(parsed=ok_1, text=""),
        *[rpd_err] * (1 + len(config.GEMINI_FALLBACK_MODELS)),
    ]

    with patch("utils.llm.time.sleep"):
        partial_res = run_serp_audit(
            input_path=trend_path,
            output_path=audited_path,
            wave2_output_path=wave2_path,
            cache_dir=config.CACHE_DIR,
            serper_api_key="test-serper",
            gemini_api_key="single-env-key",
            session=mock_session,
            genai_client_factory=lambda _k: mock_gemini_run1,
            gemini_delay_sec=0,
        )

    assert partial_res["partial"] is True
    assert partial_res["stopped_reason"] == "gemini_daily_quota"
    assert partial_res["stopped_at_keyword"] == "jwt header tool"
    assert partial_res["audited_count"] == 1
    assert partial_res["opportunities"][0]["keyword"] == "json diff tool"
    assert partial_res["serper_calls"] == 2
    assert partial_res["gemini_calls"] == 1
    saved_partial = json.loads(audited_path.read_text(encoding="utf-8"))
    assert saved_partial["partial"] is True
    assert [o["keyword"] for o in saved_partial["opportunities"]] == ["json diff tool"]

    # CLI stops cleanly (exit code 2) before Step 3b/4 when Step 3 hits daily quota, making 0 Serper calls on cached kw1/kw2.
    mock_gemini_cli = MagicMock()
    mock_gemini_cli.models.generate_content.side_effect = [
        *[rpd_err] * (1 + len(config.GEMINI_FALLBACK_MODELS)),
    ]
    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    with (
        patch("utils.llm.time.sleep"),
        patch("utils.llm.genai.Client", return_value=mock_gemini_cli),
        patch("requests.Session.post", side_effect=AssertionError("kw1 & kw2 Serper responses must come from cache")),
        patch("main.run_harvest", return_value={"total_unique_keywords": 3, "junk_filtered_count": 0, "cache_hits": 0, "network_calls": 0, "empty_seeds": []}),
        patch("main.run_trends_filter", return_value={"surviving_count": 3, "total_input_keywords": 3, "completed_batches": 1, "total_batches": 1, "cache_hits": 1, "network_calls": 0, "partial": False}),
        patch("main.run_sitemap_miner", side_effect=AssertionError("Must stop before 3b")),
        patch("main.run_cluster_and_export", side_effect=AssertionError("Must stop before 4")),
    ):
        rc = cli.main(["--step", "all", "--industry", "dev_ai"])
    assert rc == 2

    # Resume later: kw1 hits BOTH Serper + Gemini caches, kw2 hits cached Serper (0 wasted credits), kw3 runs fresh.
    ok_2 = ok_1.model_copy(update={"keyword": "jwt header tool"})
    ok_3 = ok_1.model_copy(update={"keyword": "cron check tool"})
    mock_session_resume = MagicMock()
    mock_session_resume.post.side_effect = [
        MagicMock(json=lambda: _serper_resp("cron check tool")),
    ]
    mock_gemini_resume = MagicMock()
    mock_gemini_resume.models.generate_content.side_effect = [
        SimpleNamespace(parsed=ok_2, text=""),
        SimpleNamespace(parsed=ok_3, text=""),
    ]
    resumed = run_serp_audit(
        input_path=trend_path,
        output_path=audited_path,
        wave2_output_path=wave2_path,
        cache_dir=config.CACHE_DIR,
        serper_api_key="test-serper",
        gemini_api_key="single-env-key",
        session=mock_session_resume,
        genai_client_factory=lambda _k: mock_gemini_resume,
        gemini_delay_sec=0,
    )
    assert resumed["partial"] is False
    assert resumed["serper_cache_hits"] == 2
    assert resumed["serper_calls"] == 1
    assert resumed["gemini_cache_hits"] == 1
    assert resumed["gemini_calls"] == 2
    assert {o["keyword"] for o in resumed["opportunities"]} == {
        "json diff tool",
        "jwt header tool",
        "cron check tool",
    }

    # Step 4 blueprint hitting daily quota still keeps CSV output and leaves existing blueprint untouched.
    csv_path = config.WINNING_TOOLS_CSV_PATH
    md_path = config.SITE_BLUEPRINT_MD_PATH
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("# Prior blueprint\n", encoding="utf-8")
    mock_bp_quota = MagicMock()
    mock_bp_quota.models.generate_content.side_effect = [
        *[rpd_err] * (1 + len(config.GEMINI_FALLBACK_MODELS)),
    ]
    with patch("utils.llm.time.sleep"):
        bp_res = run_cluster_and_export(
            input_path=audited_path,
            csv_output_path=csv_path,
            blueprint_output_path=md_path,
            cache_dir=config.CACHE_DIR,
            gemini_api_key="single-env-key",
            genai_client_factory=lambda _k: mock_bp_quota,
            gkp_data={"json diff tool": {"monthly_searches": 500, "cpc": 2.0}},
        )
    assert bp_res["partial"] is True
    assert bp_res["stopped_reason"] == "gemini_daily_quota"
    assert csv_path.exists()
    assert md_path.read_text(encoding="utf-8") == "# Prior blueprint\n"


def test_gkp_free_tier_bucket_midpoints_and_non_usd_currency_handling(tmp_path: Path) -> None:
    """Detect free-tier GKP bucket midpoints via blank Searches: columns and never treat INR CPC as USD."""
    from utils.keyword_planner import parse_gkp_csv

    gkp_tsv = tmp_path / "Keyword Stats real.csv"
    gkp_tsv.write_text(
        "\n".join(
            [
                "Keyword Stats 2026-12-31 at 14_32_44",
                "1 December 2022 - 30 November 2026",
                "Keyword\tCurrency\tSegmentation\tAvg. monthly searches\tTop of page bid (low range)\tTop of page bid (high range)\tSearches: Dec 2022\tSearches: Nov 2026",
                "\t\tAll\t60550.0\t\t\t\t",
                "\t\tUnited States\t60550.0\t\t\t\t",
                "board foot calculator\tINR\t\t50000.0\t1.15\t18.05\t\t",
                "meta tag checker\tINR\t\t500.0\t202.69\t799.30\t\t",
                "delay time check\tINR\t\t\t\t\t\t",
                "exact nonbucket tool\tUSD\t\t1200\t2.00\t4.00\t1100\t1300",
            ]
        ),
        encoding="utf-16",
    )

    parsed = parse_gkp_csv(gkp_tsv)
    assert "" not in parsed
    assert parsed["board foot calculator"]["monthly_searches"] == 50_000
    assert parsed["board foot calculator"]["monthly_searches_is_range"] is True
    assert parsed["board foot calculator"]["monthly_searches_min"] == 10_000
    assert parsed["board foot calculator"]["monthly_searches_max"] == 100_000
    assert parsed["board foot calculator"]["currency"] == "INR"
    assert parsed["board foot calculator"]["cpc"] == pytest.approx(9.60)
    assert parsed["delay time check"]["monthly_searches"] is None
    assert parsed["exact nonbucket tool"]["monthly_searches_is_range"] is False

    opps = [
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "board foot calculator",
            "industry": "trades_diy",
            "normalized_interest": 2.7,
            "cross_industry_interest": 29.03,
            "trend_slope": "stable",
            "audit": _make_v3_audit("board foot calculator", verdict="BUILD").model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "meta tag checker",
            "industry": "marketing_seo",
            "normalized_interest": 10.81,
            "cross_industry_interest": 5.31,
            "trend_slope": "stable",
            "audit": _make_v3_audit("meta tag checker", verdict="BUILD").model_dump(),
        },
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "keyword": "delay time check",
            "industry": "audio_video",
            "normalized_interest": 7.89,
            "cross_industry_interest": 5.58,
            "trend_slope": "stable",
            "audit": _make_v3_audit("delay time check", verdict="BUILD").model_dump(),
        },
    ]

    # Without FX rate: INR is never scored as USD ($) or given fake 5/5 value points.
    df_unconv = rank_opportunities_dataframe(opps, gkp_data=parsed)
    by_kw = df_unconv.set_index("keyword").to_dict(orient="index")
    assert by_kw["board foot calculator"]["verdict"] == "BUILD"
    assert by_kw["board foot calculator"]["demand_source"] == "gkp_range"
    assert by_kw["board foot calculator"]["currency"] == "INR"
    assert by_kw["board foot calculator"]["value_source"] == "google_keyword_planner_cpc_inr_unconverted"
    assert by_kw["board foot calculator"]["value_points"] == 0.0
    assert "$" not in by_kw["board foot calculator"]["reason"]
    assert "9.60 INR" in by_kw["board foot calculator"]["estimated_rpm_tier"]
    assert by_kw["board foot calculator"]["confidence"] == "medium"
    assert by_kw["delay time check"]["verdict"] == "CANDIDATE"

    # With explicit user FX rate: converts INR -> USD cleanly (9.60 INR ~ $0.11 vs 501.00 INR ~ $5.86).
    df_conv = rank_opportunities_dataframe(opps, gkp_data=parsed, gkp_fx_to_usd=0.0117)
    by_conv = df_conv.set_index("keyword").to_dict(orient="index")
    assert by_conv["board foot calculator"]["value_points"] < 0.25
    assert by_conv["meta tag checker"]["value_points"] == 5.0
    assert by_conv["meta tag checker"]["value_source"] == "google_keyword_planner_cpc_converted"





















