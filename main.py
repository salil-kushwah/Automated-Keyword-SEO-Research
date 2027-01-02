"""Command line for the SEO micro-tool research pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import config
from pipeline.feedback import import_gsc
from pipeline.harvest import build_seed_queries, get_cached_autocomplete, run_harvest
from pipeline.rank import run_rank
from pipeline.serp_audit import get_cached_serp, run_serp_audit, select_audit_candidates
from pipeline.sitemaps import run_sitemap_miner
from pipeline.trends import run_trends
from pipeline.volume import export_gkp_batches, keywords_needing_volume, load_audited, load_keyword_pool
from utils.cache import DiskCache
from utils.gkp import import_gkp

STEPS = ("harvest", "volume", "audit", "sitemaps", "trends", "rank")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Find micro-tool ideas with proven search volume, realistic difficulty, and ad value.",
        epilog="A full run goes: harvest -> audit -> sitemaps -> trends -> rank -> volume. "
        "The keyword lists come last so they include everything just found.",
    )
    parser.add_argument("--step", choices=[*STEPS, "all"], default="all", help="Stage to run (default: all).")
    parser.add_argument(
        "--gkp",
        type=Path,
        metavar="PATH",
        help="Import a Keyword Planner export, or a folder holding several 'Keyword Stats*.csv' files.",
    )
    parser.add_argument("--gsc", type=Path, metavar="PATH", help="Import a Search Console export (zip or Queries.csv).")
    parser.add_argument("--trends-csv", type=Path, metavar="PATH", help="Use a Google Trends multiTimeline.csv export.")
    parser.add_argument("--industry", choices=["all", *config.INDUSTRY_CONFIGS], default="all")
    parser.add_argument(
        "--budget",
        type=int,
        default=config.DEFAULT_SERP_BUDGET,
        help=f"Max new keywords to audit, 1 Serper credit each (default: {config.DEFAULT_SERP_BUDGET}).",
    )
    parser.add_argument("--country", "--gl", dest="country", help="Google country code (default: us).")
    parser.add_argument("--language", "--hl", dest="language", help="Google language code (default: en).")
    parser.add_argument("--fx-to-usd", type=float, help="Override the exchange rate for non-USD CPC.")
    parser.add_argument("--deep", action="store_true", help="Harvest a second round of platform variations.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would run. No requests, no writes.")
    args = parser.parse_args(argv)
    if args.budget < 0:
        parser.error("--budget cannot be negative")
    if args.fx_to_usd is not None and args.fx_to_usd <= 0:
        parser.error("--fx-to-usd must be positive")
    return args


def print_dry_run(workspace: config.Workspace, steps: tuple[str, ...], industry: str, budget: int) -> None:
    """Describe the planned work using only local files."""
    print(f"DRY RUN | market {workspace.gl}/{workspace.hl} | industry {industry}")
    print(f"  Keys: Serper {'set' if config.get_serper_api_key() else 'MISSING'}, "
          f"Gemini {'set' if config.get_gemini_api_key() else 'MISSING'}")
    if "harvest" in steps:
        cache = DiskCache(config.CACHE_DIR, namespace="autocomplete")
        queries = build_seed_queries(industry=industry)
        cached = sum(
            get_cached_autocomplete(q["query"], cache, gl=workspace.gl, hl=workspace.hl) is not None for q in queries
        )
        print(f"  harvest : {len(queries)} queries, {cached} cached")
    if "volume" in steps:
        print(f"  volume  : {len(load_keyword_pool(workspace, industry))} keywords known, "
              f"{len(keywords_needing_volume(workspace, industry))} need Keyword Planner data")
    if "audit" in steps:
        cache = DiskCache(config.CACHE_DIR, namespace="serper")
        ready = select_audit_candidates(workspace, industry)
        chosen = ready[:budget]
        paid = sum(get_cached_serp(c["keyword"], cache, gl=workspace.gl, hl=workspace.hl) is None for c in chosen)
        print(f"  audit   : {len(ready)} keywords ready, up to {len(chosen)} this run, about {paid} Serper credits")
    if "rank" in steps:
        print(f"  rank    : {len(load_audited(workspace))} audited keywords")


def run_pipeline(args: argparse.Namespace) -> int:
    """Run the requested work. Returns the exit code (2 = stopped early, safe to re-run)."""
    workspace = config.get_workspace(args.country, args.language)
    steps = STEPS if args.step == "all" else (args.step,)
    if args.dry_run:
        print_dry_run(workspace, steps, args.industry, args.budget)
        return 0

    stopped = False
    if args.gkp:
        res = import_gkp(args.gkp, workspace.gkp)
        print(f"[GKP] {len(res['files'])} file(s): {res['imported_count']} keywords, {res['new_count']} new, "
              f"{res['total_keywords']} stored")
    if args.gsc:
        print(f"[Search Console] Imported {import_gsc(args.gsc, workspace)['queries']} queries")

    if "harvest" in steps:
        res = run_harvest(
            workspace.raw_keywords, industry=args.industry, deep=args.deep, gl=workspace.gl, hl=workspace.hl
        )
        print(f"[Harvest] {res['found_this_run']} found, {res['total_unique_keywords']} stored, "
              f"{len(res['failed_queries'])} queries failed")
        for seed in res["empty_seeds"]:
            print(f"  nothing kept for '{seed['seed']}' ({seed['industry']}): {seed['reason']}")
        if res["partial"]:
            stopped = True
            print("[Harvest] Google stopped answering. Results so far are saved; re-run later.")

    if "audit" in steps:
        past = run_rank(workspace, fx_override=args.fx_to_usd, write=False)["rows"]
        res = run_serp_audit(workspace, industry=args.industry, budget=args.budget, past=past)
        print(f"[Audit] {res['audited_this_run']}/{res['selected']} audited, {res['serper_calls']} Serper credits used, "
              f"{len(res['rejected_by_triage'])} rejected before spending, {len(res['failed'])} failed, "
              f"{res['candidates_available']} were ready")
        if res["stopped_reason"]:
            stopped = True
            print(f"[Audit] Stopped early, progress saved: {res['stopped_reason']}")

    if "sitemaps" in steps:
        res = run_sitemap_miner(workspace, industry=args.industry)
        print(f"[Sitemaps] {res['domains_checked']} new sites checked, {res['new_keywords']} new keywords")

    if "trends" in steps:
        ranked = run_rank(workspace, fx_override=args.fx_to_usd, write=False)["rows"]
        worth_checking = [r["keyword"] for r in ranked if r["verdict"] in {"BUILD", "REVIEW"}]
        res = run_trends(workspace, worth_checking, trends_csv=args.trends_csv)
        print(f"[Trends] {res['updated']} updated, {res['stored']} stored")
        if res["stopped_reason"]:
            # Direction is a small adjustment, so a Trends outage never fails the run.
            print(f"[Trends] {res['stopped_reason']}")

    if "rank" in steps or "trends" in steps:
        _print_rank(run_rank(workspace, industry=args.industry, fx_override=args.fx_to_usd))

    # Last, so the lists include everything discovered above.
    if "volume" in steps:
        ranked = run_rank(workspace, fx_override=args.fx_to_usd, write=False)["rows"]
        too_hard = frozenset(k for r in ranked if r["verdict"] == "TOO_HARD" for k in (r["keyword"], *r["variants"]))
        _print_batches(export_gkp_batches(workspace, args.industry, too_hard), _same_scope_flags(args))
    return 2 if stopped else 0


def _print_rank(res: dict[str, Any]) -> None:
    if not res["total"]:
        print("[Rank] Nothing audited yet.")
        return
    print("[Rank] " + ", ".join(f"{name} {count}" for name, count in res["verdicts"].items() if count))
    for row in [r for r in res["in_scope"] if r["verdict"] == "BUILD"][:10]:
        print(f"  {row['rank']:>3}. {row['keyword']:<36} score {row['score']:>5.1f}  {row['reason']}")
    print(f"  -> {res['csv']}\n  -> {res['report']}")


def _same_scope_flags(args: argparse.Namespace) -> str:
    """Repeat the market and topic options, so the next command works on the same data."""
    flags = [("--country", args.country), ("--language", args.language)]
    flags.append(("--industry", args.industry if args.industry != "all" else None))
    return "".join(f" {name} {value}" for name, value in flags if value)


def _print_batches(res: dict[str, Any], flags: str = "") -> None:
    if not res["missing_count"]:
        print("[Volume] Every keyword has Keyword Planner data.")
        return
    print(f"[Volume] {res['missing_count']} keywords need volume ({res['dropped_as_not_tools']} non-tool phrases left out). In Google Ads open Keyword Planner > "
          "'Get search volume and forecasts', paste each file below, and download 'Historical metrics' as CSV:")
    for file in res["files"]:
        print(f"  {file}")
    print(f"  Then run: python main.py{flags} --gkp <downloaded file or folder>")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        return run_pipeline(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
