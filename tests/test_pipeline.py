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
from pipeline.step4_cluster_export import (
    BlueprintToolPlan,
    NicheCluster,
    SiteBlueprint,
    compute_composite_score,
    rank_opportunities_dataframe,
    run_cluster_and_export,
)
from utils.cache import DiskCache
from utils.llm import generate_structured_json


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
    assert config.TRENDS_BENCHMARK_KEYWORD in first_kw_list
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
    assert len(config.SEED_NICHES) == 16
    assert "heic" in config.SEED_NICHES
    assert "yaml to json" in config.SEED_NICHES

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
    mock_step1 = MagicMock(return_value={"total_unique_keywords": 10, "cache_hits": 0, "network_calls": 2})
    monkeypatch.setattr(cli, "run_harvest", mock_step1)

    exit_code = cli.main(["--step", "1"])
    assert exit_code == 0
    mock_step1.assert_called_once()

