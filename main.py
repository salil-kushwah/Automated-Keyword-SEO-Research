"""CLI entry point for the 100% free automated SEO micro-tool research pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import config
from pipeline.step1_harvest import build_seed_queries, run_harvest
from pipeline.step2_trends import (
    _load_raw_keywords,
    chunk_keywords,
    make_batch_cache_key,
    run_trends_filter,
)
from pipeline.step3_serp_audit import (
    SERP_AUDIT_PROMPT_VERSION,
    _load_trend_candidates,
    extract_serp_summary,
    run_serp_audit,
)
from pipeline.step4_cluster_export import (
    BLUEPRINT_PROMPT_VERSION,
    _load_audited_opportunities,
    rank_opportunities_dataframe,
    run_cluster_and_export,
)
from utils.cache import DiskCache, compute_md5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="100% Free Automated SEO Micro-Tool Research Pipeline",
    )
    parser.add_argument(
        "--step",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Pipeline stage to execute (1=Harvest, 2=Trends, 3=SERP+Audit, 4=Rank+Blueprint, all=1-4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned queries, cache hits/misses, and key status without making external API calls or writing outputs.",
    )
    return parser.parse_args(argv)


def _selected_steps(step_arg: str) -> list[int]:
    if step_arg == "all":
        return [1, 2, 3, 4]
    return [int(step_arg)]


def run_dry_run(steps: list[int]) -> dict[str, Any]:
    """Inspect config, env keys, input files, and cache coverage with zero network calls."""
    serper_present = bool(config.get_serper_api_key())
    gemini_present = bool(config.get_gemini_api_key())

    report: dict[str, Any] = {
        "dry_run": True,
        "steps": steps,
        "serper_api_key_configured": serper_present,
        "gemini_api_key_configured": gemini_present,
        "stages": {},
    }

    print("=== DRY RUN (0 external API calls, 0 files modified) ===")
    print(f"Selected steps : {steps}")
    print(f"SERPER_API_KEY : {'configured' if serper_present else 'MISSING'}")
    print(f"GEMINI_API_KEY : {'configured' if gemini_present else 'MISSING'}")

    if 1 in steps:
        ac_cache = DiskCache(config.CACHE_DIR, namespace="autocomplete")
        seed_queries = build_seed_queries()
        ac_hits = sum(1 for q in seed_queries if ac_cache.has(q["query"]))
        ac_misses = len(seed_queries) - ac_hits
        report["stages"]["step1"] = {
            "total_queries": len(seed_queries),
            "cache_hits": ac_hits,
            "uncached_calls": ac_misses,
        }
        print(
            f"[Step 1] Autocomplete: {len(seed_queries)} queries "
            f"(cached={ac_hits}, uncached={ac_misses}, ~{ac_misses * config.AUTOCOMPLETE_DELAY_SEC:.1f}s delay)"
        )

    if 2 in steps:
        tr_cache = DiskCache(config.CACHE_DIR, namespace="trends")
        if config.RAW_KEYWORDS_PATH.exists():
            raw_kws = _load_raw_keywords(config.RAW_KEYWORDS_PATH)
            batches = chunk_keywords(raw_kws, batch_size=config.TRENDS_BATCH_SIZE)
            tr_hits = sum(
                1 for b in batches if tr_cache.has(make_batch_cache_key([x["keyword"] for x in b]))
            )
            tr_misses = len(batches) - tr_hits
            report["stages"]["step2"] = {
                "input_keywords": len(raw_kws),
                "total_batches": len(batches),
                "cache_hits": tr_hits,
                "uncached_calls": tr_misses,
            }
            print(
                f"[Step 2] Google Trends: {len(raw_kws)} keywords -> {len(batches)} batches "
                f"(cached={tr_hits}, uncached={tr_misses})"
            )
        else:
            report["stages"]["step2"] = {"waiting_for": str(config.RAW_KEYWORDS_PATH)}
            print(
                f"[Step 2] Google Trends: awaiting {config.RAW_KEYWORDS_PATH.name} from Step 1"
            )

    if 3 in steps:
        serper_cache = DiskCache(config.CACHE_DIR, namespace="serper")
        gemini_cache = DiskCache(config.CACHE_DIR, namespace="gemini")
        if config.TREND_FILTERED_PATH.exists():
            candidates = _load_trend_candidates(
                config.TREND_FILTERED_PATH, max_candidates=config.MAX_SERP_CANDIDATES
            )
            serper_hits = 0
            gemini_hits = 0
            for item in candidates:
                kw = item["keyword"]
                cached_serp = serper_cache.get(kw)
                if isinstance(cached_serp, dict):
                    serper_hits += 1
                    serp_summary = extract_serp_summary(cached_serp)
                    gemini_key = {
                        "keyword": kw,
                        "model": config.GEMINI_MODEL,
                        "prompt_version": SERP_AUDIT_PROMPT_VERSION,
                        "serp_md5": compute_md5(serp_summary),
                    }
                    if gemini_cache.has(gemini_key):
                        gemini_hits += 1
            serper_misses = len(candidates) - serper_hits
            gemini_misses = len(candidates) - gemini_hits
            report["stages"]["step3"] = {
                "candidates": len(candidates),
                "serper_cache_hits": serper_hits,
                "serper_credits_needed": serper_misses,
                "gemini_cache_hits": gemini_hits,
                "gemini_calls_needed": gemini_misses,
            }
            print(
                f"[Step 3] SERP Audit: {len(candidates)} candidates (cap={config.MAX_SERP_CANDIDATES}) | "
                f"Serper cached={serper_hits}, needed={serper_misses} | "
                f"Gemini cached={gemini_hits}, needed={gemini_misses}"
            )
        else:
            report["stages"]["step3"] = {"waiting_for": str(config.TREND_FILTERED_PATH)}
            print(
                f"[Step 3] SERP Audit: awaiting {config.TREND_FILTERED_PATH.name} from Step 2 "
                f"(cap={config.MAX_SERP_CANDIDATES})"
            )

    if 4 in steps:
        bp_cache = DiskCache(config.CACHE_DIR, namespace="blueprint")
        if config.AUDITED_OPPORTUNITIES_PATH.exists():
            opps = _load_audited_opportunities(config.AUDITED_OPPORTUNITIES_PATH)
            ranked_df = rank_opportunities_dataframe(opps)
            build_df = ranked_df[ranked_df["verdict"] == "BUILD"]
            top_tools = build_df.head(config.TOP_BLUEPRINT_COUNT).to_dict(orient="records")
            bp_cached = (
                True
                if not top_tools
                else bp_cache.has(
                    {
                        "model": config.GEMINI_MODEL,
                        "prompt_version": BLUEPRINT_PROMPT_VERSION,
                        "tools_md5": compute_md5(top_tools),
                    }
                )
            )
            report["stages"]["step4"] = {
                "audited_opportunities": len(ranked_df),
                "top_blueprint_count": len(top_tools),
                "blueprint_cache_hit": bp_cached,
                "top_preview": [row["keyword"] for row in top_tools[:5]],
            }
            print(
                f"[Step 4] Cluster & Export: {len(ranked_df)} opportunities | "
                f"Blueprint cached={bp_cached} | Top preview: {[r['keyword'] for r in top_tools[:5]]}"
            )
        else:
            report["stages"]["step4"] = {"waiting_for": str(config.AUDITED_OPPORTUNITIES_PATH)}
            print(
                f"[Step 4] Cluster & Export: awaiting {config.AUDITED_OPPORTUNITIES_PATH.name} from Step 3"
            )

    return report


def run_pipeline(step_arg: str = "all", dry_run: bool = False) -> dict[str, Any]:
    """Execute selected pipeline stages or dry-run inspection."""
    steps = _selected_steps(step_arg)
    if dry_run:
        return run_dry_run(steps)

    results: dict[str, Any] = {}

    if 1 in steps:
        print("[Step 1] Harvesting keywords from Google Autocomplete...")
        res1 = run_harvest()
        results["step1"] = res1
        print(
            f"[Step 1] Done: {res1['total_unique_keywords']} unique keywords "
            f"(cache_hits={res1['cache_hits']}, network_calls={res1['network_calls']})"
        )

    if 2 in steps:
        print("[Step 2] Checking 5-year US demand & trend slopes via Google Trends...")
        res2 = run_trends_filter()
        results["step2"] = res2
        print(
            f"[Step 2] Done: {res2['surviving_count']} surviving / {res2['total_input_keywords']} total "
            f"(batches={res2['completed_batches']}/{res2['total_batches']}, "
            f"cache_hits={res2['cache_hits']}, network_calls={res2['network_calls']})"
        )
        if res2.get("partial"):
            print(
                "[Step 2] WARNING: Stopped early due to Google Trends 429 rate limit. "
                "Completed batches were cached and saved; re-run `--step 2` later to resume."
            )
            if len(steps) > 1:
                results["stopped_early"] = True
                return results

    if 3 in steps:
        print("[Step 3] Fetching top-5 SERPs (Serper.dev) and auditing with Gemini...")
        res3 = run_serp_audit()
        results["step3"] = res3
        print(
            f"[Step 3] Done: audited={res3['audited_count']}, build_verdicts={res3['build_count']} "
            f"(serper_calls={res3['serper_calls']}, gemini_calls={res3['gemini_calls']})"
        )

    if 4 in steps:
        print("[Step 4] Ranking opportunities and generating 20-tool site blueprint...")
        res4 = run_cluster_and_export()
        results["step4"] = res4
        print(
            f"[Step 4] Done: ranked={res4['total_ranked']} -> {res4['csv_path']} | "
            f"blueprint ({res4['top_blueprint_count']} tools, {res4['cluster_count']} clusters) -> {res4['blueprint_path']}"
        )

    return results


def main(argv: list[str] | None = None) -> int:
    """CLI main entry point."""
    args = parse_args(argv)
    try:
        summary = run_pipeline(step_arg=args.step, dry_run=args.dry_run)
        if summary.get("stopped_early"):
            return 2
        return 0
    except Exception as exc:  # noqa: BLE001 - clean CLI error message
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

