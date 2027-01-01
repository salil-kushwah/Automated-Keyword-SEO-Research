"""CLI entry point for the 100% free multi-industry SEO micro-tool research pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from pipeline.step1_harvest import build_seed_queries, get_cached_autocomplete, run_harvest
from pipeline.step2_trends import (
    _read_trends_cache_entry,
    chunk_keywords,
    group_keywords_by_industry,
    load_raw_keywords,
    make_batch_cache_key,
    run_trends_filter,
)
from pipeline.step3_serp_audit import (
    SERP_AUDIT_PROMPT_VERSION,
    _load_trend_candidates,
    extract_serp_summary,
    get_cached_serp,
    run_serp_audit,
)
from pipeline.step3b_sitemap_miner import collect_sitemap_candidate_domains, run_sitemap_miner
from pipeline.step4_cluster_export import (
    BLUEPRINT_PROMPT_VERSION,
    _load_audited_opportunities,
    rank_opportunities_dataframe,
    run_cluster_and_export,
)
from utils.cache import DiskCache, compute_md5
from utils.keyword_planner import import_gkp_csv
from utils.storage import atomic_write_json, filter_compatible_records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="100% Free Multi-Industry Automated SEO Micro-Tool Research Pipeline",
    )
    parser.add_argument(
        "--step",
        choices=["1", "2", "3", "3b", "4", "gkp", "all"],
        default="all",
        help="Pipeline stage to execute (1=Harvest, 2=Trends, 3=SERP+Audit, 3b=Sitemap Miner, 4=Rank+Blueprint, gkp=Import GKP CSV, all=1..4).",
    )
    parser.add_argument(
        "--gkp-csv",
        type=Path,
        default=None,
        help="Path to a Google Keyword Planner CSV/TSV export (imports monthly searches & CPC into data/gkp_keywords.json).",
    )
    parser.add_argument(
        "--gkp-fx-to-usd",
        type=float,
        default=None,
        help="Optional FX multiplier to convert non-USD GKP CPC values (e.g. INR -> USD) into normalized CPC value points.",
    )
    parser.add_argument(
        "--trends-csv",
        type=Path,
        default=None,
        help="Path to a Google Trends CSV export (multiTimeline.csv or keyword,avg_interest backup) when pytrends fails.",
    )
    parser.add_argument(
        "--country",
        "--gl",
        dest="country",
        default=None,
        help="Target Google country code across Autocomplete, Trends, and Serper (default: us).",
    )
    parser.add_argument(
        "--language",
        "--hl",
        dest="language",
        default=None,
        help="Target Google language code across Autocomplete, Trends, and Serper (default: en).",
    )
    parser.add_argument(
        "--industry",
        choices=["all", *config.INDUSTRY_CONFIGS.keys()],
        default="all",
        help="Target industry key or 'all' across all 9 industries.",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Enable 2nd-hop platform-modifier Autocomplete expansion in Step 1.",
    )
    parser.add_argument(
        "--wave2",
        action="store_true",
        help="Deduplicate Wave 2 keywords (relatedSearches + sitemaps) against Wave 1 and run Steps 2 -> 3 -> 4.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview per-industry query counts, cache coverage, and Serper credit estimates with 0 external calls.",
    )
    return parser.parse_args(argv)


def _selected_steps(step_arg: str) -> list[str]:
    if step_arg == "all":
        return ["1", "2", "3", "3b", "4"]
    return [step_arg]


def load_wave2_candidates(
    *,
    related_path: Path = config.WAVE2_RELATED_KEYWORDS_PATH,
    sitemap_path: Path = config.SITEMAP_KEYWORDS_PATH,
    audited_path: Path = config.AUDITED_OPPORTUNITIES_PATH,
    raw_path: Path = config.RAW_KEYWORDS_PATH,
    industry: str = "all",
) -> list[dict[str, Any]]:
    """Load and deduplicate Wave 2 keywords against already-audited/Wave 1 keywords."""
    seen_existing: set[str] = set()
    if audited_path.exists():
        audited_data = json.loads(audited_path.read_text(encoding="utf-8"))
        for opp in audited_data.get("opportunities", []):
            if opp.get("keyword"):
                seen_existing.add(str(opp["keyword"]).strip().lower())
    if raw_path.exists():
        raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
        for rec in raw_data.get("keywords", []):
            if isinstance(rec, dict) and rec.get("keyword"):
                seen_existing.add(str(rec["keyword"]).strip().lower())

    merged: list[dict[str, Any]] = []
    seen_wave2: set[str] = set()
    for src_path in (related_path, sitemap_path):
        if not src_path.exists():
            continue
        payload = json.loads(src_path.read_text(encoding="utf-8"))
        for item in payload.get("keywords", []):
            kw = str(item.get("keyword") or "").strip().lower()
            ind = str(item.get("industry") or "general")
            if industry != "all" and ind != industry:
                continue
            if not kw or kw in seen_existing or kw in seen_wave2:
                continue
            seen_wave2.add(kw)
            merged.append(
                {
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "keyword": kw,
                    "industry": ind,
                    "seed": item.get("parent_keyword") or item.get("source_domain") or "",
                    "modifier": item.get("source") or "sitemap",
                    "source_queries": [],
                }
            )
    return merged


def merge_audited_opportunities(
    wave1_path: Path,
    wave2_path: Path,
) -> dict[str, Any]:
    """Merge Wave 1 and Wave 2 audited opportunities into `wave1_path` deduplicated by keyword."""
    wave1_data = (
        json.loads(wave1_path.read_text(encoding="utf-8"))
        if wave1_path.exists()
        else {"opportunities": []}
    )
    wave2_data = (
        json.loads(wave2_path.read_text(encoding="utf-8"))
        if wave2_path.exists()
        else {"opportunities": []}
    )

    w1_items, _ = filter_compatible_records(
        [o for o in wave1_data.get("opportunities", []) if isinstance(o, dict)],
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    w2_items, _ = filter_compatible_records(
        [o for o in wave2_data.get("opportunities", []) if isinstance(o, dict)],
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    by_kw: dict[str, dict[str, Any]] = {}
    for opp in w1_items:
        kw = str(opp.get("keyword") or "").strip().lower()
        if kw:
            by_kw[kw] = opp
    for opp in w2_items:
        kw = str(opp.get("keyword") or "").strip().lower()
        if kw:
            by_kw[kw] = opp

    merged_list = list(by_kw.values())
    merged_payload = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "audited_count": len(merged_list),
        "build_count": sum(
            1 for item in merged_list if item.get("audit", {}).get("verdict") == "BUILD"
        ),
        "opportunities": merged_list,
    }
    atomic_write_json(wave1_path, merged_payload)
    return merged_payload


def run_dry_run(
    steps: list[str],
    *,
    industry: str = "all",
    deep: bool = False,
    wave2: bool = False,
    country: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Inspect config, env keys, per-industry estimates, and cache hits with 0 API calls."""
    serper_present = bool(config.get_serper_api_key())
    gemini_present = bool(config.get_gemini_api_key())
    industries = config.get_selected_industries(industry)
    locale = config.resolve_locale(country=country, language=language)

    report: dict[str, Any] = {
        "dry_run": True,
        "steps": steps,
        "industry": industry,
        "industries": industries,
        "country": locale["gl"],
        "language": locale["hl"],
        "deep": deep,
        "wave2": wave2,
        "serper_api_key_configured": serper_present,
        "gemini_api_key_configured": gemini_present,
        "stages": {},
    }

    print("=== DRY RUN (0 external API calls, 0 files modified) ===")
    print(f"Selected steps : {steps}")
    print(f"Industry       : {industry} ({len(industries)} selected) | locale={locale['gl']}/{locale['hl']} | deep={deep} | wave2={wave2}")
    print(f"SERPER_API_KEY : {'configured' if serper_present else 'MISSING'}")
    print(f"GEMINI_API_KEY : {'configured' if gemini_present else 'MISSING'}")

    if wave2:
        w2_candidates = load_wave2_candidates(industry=industry)
        by_ind: dict[str, int] = defaultdict(int)
        for item in w2_candidates:
            by_ind[item["industry"]] += 1
        est_serper = sum(
            min(cnt, config.MAX_SERP_CANDIDATES_PER_INDUSTRY) for cnt in by_ind.values()
        )
        report["stages"]["wave2"] = {
            "total_new_candidates": len(w2_candidates),
            "by_industry": dict(sorted(by_ind.items())),
            "estimated_max_serper_credits": est_serper,
        }
        print(
            f"[Wave 2] {len(w2_candidates)} deduplicated candidates across {len(by_ind)} industries "
            f"(max Serper credits={est_serper})"
        )
        for ind_key, cnt in sorted(by_ind.items()):
            print(f"  - {ind_key}: {cnt} candidates")
        return report

    if "1" in steps:
        ac_cache = DiskCache(config.CACHE_DIR, namespace="autocomplete")
        seed_queries = build_seed_queries(industry=industry)
        ac_hits = sum(
            1
            for q in seed_queries
            if get_cached_autocomplete(q["query"], ac_cache, gl=locale["gl"], hl=locale["hl"]) is not None
        )
        ac_misses = len(seed_queries) - ac_hits
        per_ind_queries: dict[str, dict[str, int]] = {}
        for ind_key in industries:
            ind_qs = [q for q in seed_queries if q["industry"] == ind_key]
            ind_hits = sum(
                1
                for q in ind_qs
                if get_cached_autocomplete(q["query"], ac_cache, gl=locale["gl"], hl=locale["hl"]) is not None
            )
            per_ind_queries[ind_key] = {
                "queries": len(ind_qs),
                "cached": ind_hits,
                "uncached": len(ind_qs) - ind_hits,
            }
        report["stages"]["step1"] = {
            "total_queries": len(seed_queries),
            "cache_hits": ac_hits,
            "uncached_calls": ac_misses,
            "per_industry": per_ind_queries,
        }
        print(
            f"[Step 1] Autocomplete: {len(seed_queries)} queries across {len(industries)} industries "
            f"(cached={ac_hits}, uncached={ac_misses}, ~{ac_misses * config.AUTOCOMPLETE_DELAY_SEC:.1f}s delay)"
        )
        for ind_key, stats in per_ind_queries.items():
            bench = config.get_industry_benchmark(ind_key)
            print(
                f"  - {ind_key:20s}: {stats['queries']} queries "
                f"(cached={stats['cached']}, uncached={stats['uncached']}) | benchmark='{bench}'"
            )

    if "2" in steps:
        tr_cache = DiskCache(config.CACHE_DIR, namespace="trends")
        if config.RAW_KEYWORDS_PATH.exists():
            raw_kws = load_raw_keywords(config.RAW_KEYWORDS_PATH, industry=industry)
            grouped = group_keywords_by_industry(raw_kws)
            total_batches = 0
            tr_hits = 0
            for ind_key, items in grouped.items():
                bench = config.get_industry_benchmark(ind_key)
                batches = chunk_keywords(items, batch_size=config.TRENDS_BATCH_SIZE)
                total_batches += len(batches)
                tr_hits += sum(
                    1
                    for b in batches
                    if _read_trends_cache_entry(
                        tr_cache,
                        make_batch_cache_key(
                            [x["keyword"] for x in b],
                            benchmark_keyword=bench,
                            geo=locale["trends_geo"],
                        ),
                    )[0]
                    is not None
                )
            tr_misses = total_batches - tr_hits
            report["stages"]["step2"] = {
                "input_keywords": len(raw_kws),
                "total_batches": total_batches,
                "cache_hits": tr_hits,
                "uncached_calls": tr_misses,
            }
            print(
                f"[Step 2] Google Trends: {len(raw_kws)} keywords -> {total_batches} benchmarked batches "
                f"(cached={tr_hits}, uncached={tr_misses})"
            )
        else:
            report["stages"]["step2"] = {"waiting_for": str(config.RAW_KEYWORDS_PATH)}
            print(
                f"[Step 2] Google Trends: awaiting {config.RAW_KEYWORDS_PATH.name} from Step 1"
            )

    if "3" in steps:
        serper_cache = DiskCache(config.CACHE_DIR, namespace="serper")
        gemini_cache = DiskCache(config.CACHE_DIR, namespace="gemini")
        if config.TREND_FILTERED_PATH.exists():
            candidates = _load_trend_candidates(
                config.TREND_FILTERED_PATH,
                industry=industry,
                max_per_industry=config.MAX_SERP_CANDIDATES_PER_INDUSTRY,
            )
            serper_hits = 0
            gemini_hits = 0
            per_ind_counts: dict[str, int] = defaultdict(int)
            for item in candidates:
                per_ind_counts[str(item.get("industry") or "general")] += 1
                kw = item["keyword"]
                cached_serp = get_cached_serp(
                    kw,
                    serper_cache,
                    gl=locale["gl"],
                    num_results=config.SERPER_NUM_RESULTS,
                    hl=locale["hl"],
                )
                if cached_serp is not None:
                    serper_hits += 1
                    serp_summary = extract_serp_summary(cached_serp)
                    serp_md5 = compute_md5(serp_summary)
                    if any(
                        gemini_cache.has(
                            {
                                "keyword": kw,
                                "model": m,
                                "prompt_version": SERP_AUDIT_PROMPT_VERSION,
                                "serp_md5": serp_md5,
                            }
                        )
                        for m in dict.fromkeys([config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS])
                    ):
                        gemini_hits += 1
            serper_misses = len(candidates) - serper_hits
            gemini_misses = len(candidates) - gemini_hits
            report["stages"]["step3"] = {
                "candidates": len(candidates),
                "max_per_industry": config.MAX_SERP_CANDIDATES_PER_INDUSTRY,
                "per_industry": dict(sorted(per_ind_counts.items())),
                "serper_cache_hits": serper_hits,
                "serper_credits_needed": serper_misses,
                "gemini_cache_hits": gemini_hits,
                "gemini_calls_needed": gemini_misses,
            }
            print(
                f"[Step 3] SERP Audit: {len(candidates)} candidates "
                f"(cap={config.MAX_SERP_CANDIDATES_PER_INDUSTRY}/industry) | "
                f"Serper cached={serper_hits}, needed={serper_misses} | "
                f"Gemini cached={gemini_hits}, needed={gemini_misses}"
            )
        else:
            est_max_credits = len(industries) * config.MAX_SERP_CANDIDATES_PER_INDUSTRY
            report["stages"]["step3"] = {
                "waiting_for": str(config.TREND_FILTERED_PATH),
                "max_estimated_serper_credits": est_max_credits,
            }
            print(
                f"[Step 3] SERP Audit: awaiting {config.TREND_FILTERED_PATH.name} "
                f"(cap={config.MAX_SERP_CANDIDATES_PER_INDUSTRY}/industry, max ~{est_max_credits} Serper credits)"
            )

    if "3b" in steps:
        sitemap_cache = DiskCache(config.CACHE_DIR, namespace="sitemaps")
        if config.AUDITED_OPPORTUNITIES_PATH.exists():
            opps = _load_audited_opportunities(config.AUDITED_OPPORTUNITIES_PATH, industry=industry)
            domains, skipped = collect_sitemap_candidate_domains(opps, industry=industry)
            cached_domains = sum(
                1 for d in domains if sitemap_cache.has(f"https://{d['domain']}/sitemap.xml")
            )
            report["stages"]["step3b"] = {
                "domains_queued": len(domains),
                "domains_skipped": skipped,
                "cached_domains": cached_domains,
            }
            print(
                f"[Step 3b] Sitemap Miner: {len(domains)} indie domains queued "
                f"(cap={config.MAX_SITEMAP_DOMAINS}, skipped_blocklist={skipped}, cached={cached_domains})"
            )
        else:
            report["stages"]["step3b"] = {
                "waiting_for": str(config.AUDITED_OPPORTUNITIES_PATH),
                "max_domains": config.MAX_SITEMAP_DOMAINS,
            }
            print(
                f"[Step 3b] Sitemap Miner: awaiting {config.AUDITED_OPPORTUNITIES_PATH.name} "
                f"(cap={config.MAX_SITEMAP_DOMAINS} domains)"
            )

    if "4" in steps:
        bp_cache = DiskCache(config.CACHE_DIR, namespace="blueprint")
        if config.AUDITED_OPPORTUNITIES_PATH.exists():
            opps = _load_audited_opportunities(config.AUDITED_OPPORTUNITIES_PATH, industry="all")
            ranked_df = rank_opportunities_dataframe(opps)
            scoped_df = ranked_df if industry == "all" else ranked_df[ranked_df["industry"] == industry]
            build_df = scoped_df[scoped_df["verdict"] == "BUILD"]
            top_tools = build_df.head(config.TOP_BLUEPRINT_COUNT).to_dict(orient="records")
            bp_cached = (
                True
                if not top_tools
                else any(
                    bp_cache.has(
                        {
                            "model": m,
                            "prompt_version": BLUEPRINT_PROMPT_VERSION,
                            "tools_md5": compute_md5(top_tools),
                        }
                    )
                    for m in dict.fromkeys([config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS])
                )
            )
            report["stages"]["step4"] = {
                "audited_opportunities": len(ranked_df),
                "build_opportunities": len(build_df),
                "top_blueprint_count": len(top_tools),
                "blueprint_cache_hit": bp_cached,
                "top_preview": [row["keyword"] for row in top_tools[:5]],
            }
            print(
                f"[Step 4] Cluster & Export: {len(ranked_df)} opportunities ({len(build_df)} BUILD) | "
                f"Blueprint cached={bp_cached} (top={len(top_tools)}) | Top preview: {[r['keyword'] for r in top_tools[:5]]}"
            )
        else:
            report["stages"]["step4"] = {"waiting_for": str(config.AUDITED_OPPORTUNITIES_PATH)}
            print(
                f"[Step 4] Cluster & Export: awaiting {config.AUDITED_OPPORTUNITIES_PATH.name} from Step 3"
            )

    return report


def run_wave2_pipeline(industry: str = "all") -> dict[str, Any]:
    """Run Steps 2 -> 3 -> 4 on deduplicated Wave 2 keywords and merge into Wave 1 outputs."""
    candidates = load_wave2_candidates(industry=industry)
    if not candidates:
        print("[Wave 2] No new deduplicated Wave 2 candidates found.")
        return {"wave2_candidates": 0}

    atomic_write_json(config.WAVE2_MERGED_KEYWORDS_PATH, {"keywords": candidates})
    print(f"[Wave 2] Loaded {len(candidates)} new candidates -> running Steps 2, 3, 4...")

    res2 = run_trends_filter(
        input_path=config.WAVE2_MERGED_KEYWORDS_PATH,
        output_path=config.WAVE2_TREND_FILTERED_PATH,
        industry=industry,
    )
    print(
        f"[Wave 2 / Step 2] Done: {res2['surviving_count']} surviving / {res2['total_input_keywords']} total"
    )
    if res2.get("partial"):
        print("[Wave 2 / Step 2] WARNING: Google Trends 429 hit; partial progress cached.")
        return {"wave2_candidates": len(candidates), "step2": res2, "stopped_early": True}

    res3 = run_serp_audit(
        input_path=config.WAVE2_TREND_FILTERED_PATH,
        output_path=config.WAVE2_AUDITED_OPPORTUNITIES_PATH,
        industry=industry,
    )
    print(
        f"[Wave 2 / Step 3] Done: audited={res3['audited_count']}, build_verdicts={res3['build_count']}"
    )
    if res3.get("partial"):
        print(
            "[Wave 2 / Step 3] WARNING: Gemini daily quota hit; partial progress cached and saved."
        )
        return {
            "wave2_candidates": len(candidates),
            "step2": res2,
            "step3": res3,
            "stopped_early": True,
        }

    merged = merge_audited_opportunities(
        config.AUDITED_OPPORTUNITIES_PATH,
        config.WAVE2_AUDITED_OPPORTUNITIES_PATH,
    )
    print(
        f"[Wave 2] Merged total audited opportunities: {merged['audited_count']} ({merged['build_count']} BUILD)"
    )

    res4 = run_cluster_and_export(industry=industry)
    if res4.get("stopped"):
        print("[Wave 2 / Step 4] Stopped: no compatible rows found; no output written.")
        return {"wave2_candidates": len(candidates), "step2": res2, "step3": res3, "step4": res4}
    if res4.get("partial"):
        print(
            f"[Wave 2 / Step 4] WARNING: Gemini daily quota hit during blueprint; CSV saved -> {res4['csv_path']}"
        )
        return {"wave2_candidates": len(candidates), "step2": res2, "step3": res3, "step4": res4, "stopped_early": True}
    print(
        f"[Wave 2 / Step 4] Done: ranked={res4['total_ranked']} -> {res4['csv_path']} | "
        f"blueprint ({res4['top_blueprint_count']} tools, {res4['cluster_count']} clusters) -> {res4['blueprint_path']}"
    )
    return {"wave2_candidates": len(candidates), "step2": res2, "step3": res3, "step4": res4}


def run_pipeline(
    step_arg: str = "all",
    *,
    industry: str = "all",
    deep: bool = False,
    wave2: bool = False,
    dry_run: bool = False,
    gkp_csv: Path | None = None,
    gkp_fx_to_usd: float | None = None,
    trends_csv: Path | None = None,
    country: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Execute selected pipeline stages or dry-run inspection."""
    steps = _selected_steps(step_arg)
    if dry_run:
        return run_dry_run(
            steps,
            industry=industry,
            deep=deep,
            wave2=wave2,
            country=country,
            language=language,
        )

    locale_overridden = country is not None or language is not None
    locale = config.resolve_locale(country=country, language=language)

    results: dict[str, Any] = {}
    if gkp_csv is not None:
        gkp_res = import_gkp_csv(Path(gkp_csv))
        results["gkp"] = gkp_res
        print(
            f"[GKP] Imported {gkp_res['imported_count']} keywords "
            f"(total stored={gkp_res['total_keywords']}) -> {config.GKP_IMPORTED_PATH}"
        )
        if step_arg == "gkp":
            return results
    elif step_arg == "gkp":
        raise ValueError("--gkp-csv PATH is required when --step gkp is selected.")

    if wave2:
        return run_wave2_pipeline(industry=industry)

    if "1" in steps:
        print(
            f"[Step 1] Harvesting keywords from Google Autocomplete "
            f"(industry={industry}, deep={deep}, locale={locale['gl']}/{locale['hl']})..."
        )
        res1 = (
            run_harvest(industry=industry, deep=deep, gl=locale["gl"], hl=locale["hl"])
            if locale_overridden
            else run_harvest(industry=industry, deep=deep)
        )
        results["step1"] = res1
        print(
            f"[Step 1] Done: {res1['total_unique_keywords']} unique keywords "
            f"(junk_filtered={res1['junk_filtered_count']}, cache_hits={res1['cache_hits']}, network_calls={res1['network_calls']})"
        )
        empty_seeds = res1.get("empty_seeds") or []
        if empty_seeds:
            labels = ", ".join(f"{e['industry']}:{e['seed']}" for e in empty_seeds)
            print(f"[Step 1] Empty seeds returning 0 kept keywords ({len(empty_seeds)}): {labels}")

    if "2" in steps:
        print(
            f"[Step 2] Checking per-industry benchmarked 5-year demand "
            f"(industry={industry}, geo={locale['trends_geo']}, hl={locale['trends_hl']}"
            + (f", trends_csv={trends_csv}" if trends_csv is not None else "")
            + ")..."
        )
        step2_kwargs: dict[str, Any] = {}
        if locale_overridden:
            step2_kwargs["geo"] = locale["trends_geo"]
            step2_kwargs["hl"] = locale["trends_hl"]
        if trends_csv is not None:
            step2_kwargs["trends_csv"] = trends_csv
        res2 = run_trends_filter(industry=industry, **step2_kwargs)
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

    if "3" in steps:
        print(
            f"[Step 3] Fetching top-{config.SERPER_NUM_RESULTS} SERPs "
            f"(cap={config.MAX_SERP_CANDIDATES_PER_INDUSTRY}/industry, locale={locale['gl']}/{locale['hl']}) "
            "and auditing with Gemini..."
        )
        res3 = (
            run_serp_audit(industry=industry, gl=locale["gl"], hl=locale["hl"])
            if locale_overridden
            else run_serp_audit(industry=industry)
        )
        results["step3"] = res3
        print(
            f"[Step 3] Done: audited={res3['audited_count']}, "
            f"candidate_verdicts={res3.get('candidate_count', 0)}, build_verdicts={res3['build_count']}, "
            f"wave2_related={res3['wave2_related_count']} (serper_calls={res3['serper_calls']}, gemini_calls={res3['gemini_calls']})"
        )
        if res3.get("partial"):
            print(
                "[Step 3] WARNING: Stopped early due to Gemini daily quota limit. "
                "Completed audits were cached and saved; re-run `--step 3` later to resume."
            )
            results["stopped_early"] = True
            return results

    if "3b" in steps:
        print(f"[Step 3b] Mining indie competitor sitemaps from BUILD results (industry={industry})...")
        res3b = run_sitemap_miner(industry=industry)
        results["step3b"] = res3b
        print(
            f"[Step 3b] Done: domains_checked={res3b['domains_checked']}, "
            f"keywords_mined={res3b['total_keywords']} (cache_hits={res3b['cache_hits']}, network_calls={res3b['network_calls']})"
        )

    if "4" in steps:
        print(f"[Step 4] Ranking opportunities and generating {config.TOP_BLUEPRINT_COUNT}-tool site blueprint...")
        res4 = (
            run_cluster_and_export(industry=industry, gkp_fx_to_usd=gkp_fx_to_usd)
            if gkp_fx_to_usd is not None
            else run_cluster_and_export(industry=industry)
        )
        results["step4"] = res4
        if res4.get("stopped"):
            print("[Step 4] Stopped: no compatible opportunity rows found; no output written.")
        elif res4.get("partial"):
            print(
                f"[Step 4] WARNING: Stopped early on Gemini daily quota during blueprint. "
                f"Ranked CSV saved -> {res4['csv_path']}; re-run `--step 4` later to generate blueprint."
            )
            results["stopped_early"] = True
        else:
            print(
                f"[Step 4] Done: ranked={res4['total_ranked']} ({res4['total_build']} BUILD) -> {res4['csv_path']} | "
                f"blueprint ({res4['top_blueprint_count']} tools, {res4['cluster_count']} clusters) -> {res4['blueprint_path']}"
            )

    return results


def main(argv: list[str] | None = None) -> int:
    """CLI main entry point."""
    args = parse_args(argv)
    try:
        summary = run_pipeline(
            step_arg=args.step,
            industry=args.industry,
            deep=args.deep,
            wave2=args.wave2,
            dry_run=args.dry_run,
            gkp_csv=args.gkp_csv,
            gkp_fx_to_usd=args.gkp_fx_to_usd,
            trends_csv=args.trends_csv,
            country=args.country,
            language=args.language,
        )
        if summary.get("stopped_early"):
            return 2
        return 0
    except Exception as exc:  # noqa: BLE001 - clean CLI error message
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
