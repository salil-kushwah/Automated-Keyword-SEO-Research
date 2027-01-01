"""Stage 1: Multi-industry keyword harvesting from Google Autocomplete with pre-SERP filtering."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

import config
from utils.cache import DiskCache
from utils.filters import has_stale_year, matches_blocklist
from utils.storage import atomic_write_json, upsert_records


class AutocompleteResponseError(RuntimeError):
    """Raised when Google returns something other than suggestions (block page, captcha)."""


def is_autocomplete_xml(text: str) -> bool:
    """Return True only for a genuine suggestions document, even if it holds none."""
    try:
        return ET.fromstring(text).tag == "toplevel"
    except (ET.ParseError, TypeError):
        return False


def build_seed_queries(
    industry: str = "all",
    seeds: list[str] | None = None,
    modifiers: list[str] | None = None,
    industry_configs: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build industry-tagged seed + modifier query pairs for Google Autocomplete."""
    modifier_list = modifiers if modifiers is not None else config.INTENT_MODIFIERS
    configs = industry_configs if industry_configs is not None else config.INDUSTRY_CONFIGS

    if seeds is not None:
        ind_label = industry if industry != "all" else "custom"
        pairs = [(ind_label, seeds)]
    else:
        if industry == "all":
            selected = list(configs.keys())
        elif industry in configs:
            selected = [industry]
        else:
            raise ValueError(
                f"Unknown industry '{industry}'. Valid options: {', '.join(configs.keys())}"
            )
        pairs = [(ind, list(configs[ind]["seeds"])) for ind in selected]

    queries: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ind_key, seed_list in pairs:
        topic_modifiers = modifier_list
        if modifiers is None:
            topic_modifiers = configs.get(ind_key, {}).get("modifiers") or modifier_list
        for seed in seed_list:
            clean_seed = seed.strip().lower()
            if not clean_seed:
                continue
            for modifier in topic_modifiers:
                clean_mod = modifier.strip().lower()
                if not clean_mod:
                    continue
                query = f"{clean_seed} {clean_mod}"
                if (ind_key, query) in seen:
                    continue
                seen.add((ind_key, query))
                queries.append(
                    {
                        "query": query,
                        "industry": ind_key,
                        "seed": clean_seed,
                        "modifier": clean_mod,
                    }
                )
    return queries


def make_autocomplete_cache_key(
    query: str,
    gl: str = config.DEFAULT_COUNTRY,
    hl: str = config.DEFAULT_LANGUAGE,
) -> dict[str, str]:
    """Create locale-aware cache key for Google Autocomplete requests."""
    return {"q": query, "gl": gl.lower(), "hl": hl.lower()}


def parse_autocomplete_xml(xml_text: str) -> list[str]:
    """Parse `<suggestion data="..."/>` elements from Google Autocomplete XML."""
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    suggestions: list[str] = []
    for elem in root.findall(".//suggestion"):
        value = (elem.attrib.get("data") or "").strip().lower()
        if value:
            suggestions.append(value)
    return suggestions


def _decode_cached_autocomplete(cached: Any) -> list[str] | None:
    xml = cached.get("xml") if isinstance(cached, dict) else cached
    if isinstance(xml, str):
        # A cached block page is a miss, not "no suggestions".
        return parse_autocomplete_xml(xml) if is_autocomplete_xml(xml) else None
    if isinstance(cached, list):
        return [str(item).strip().lower() for item in cached if str(item).strip()]
    return None


def get_cached_autocomplete(
    query: str,
    cache: DiskCache,
    gl: str = config.DEFAULT_COUNTRY,
    hl: str = config.DEFAULT_LANGUAGE,
) -> list[str] | None:
    """Lookup Autocomplete cache by `(q, gl, hl)` with legacy US/en bare-string fallback."""
    structured = make_autocomplete_cache_key(query, gl=gl, hl=hl)
    cached = cache.get(structured)
    if cached is not None:
        return _decode_cached_autocomplete(cached)
    if gl.lower() == "us" and hl.lower() == "en":
        legacy = cache.get(query)
        if legacy is not None:
            return _decode_cached_autocomplete(legacy)
    return None


def fetch_autocomplete_suggestions(
    query: str,
    cache: DiskCache,
    session: requests.Session | None = None,
    delay_sec: float = config.AUTOCOMPLETE_DELAY_SEC,
    gl: str = config.DEFAULT_COUNTRY,
    hl: str = config.DEFAULT_LANGUAGE,
) -> tuple[list[str], bool]:
    """Fetch Google Autocomplete suggestions for `query`, using locale-aware MD5 cache."""
    cached_suggestions = get_cached_autocomplete(query, cache=cache, gl=gl, hl=hl)
    if cached_suggestions is not None:
        return cached_suggestions, True

    http = session or requests.Session()
    params = {
        "output": "toolbar",
        "gl": gl,
        "hl": hl,
        "q": query,
    }
    response = http.get(
        config.AUTOCOMPLETE_URL,
        params=params,
        timeout=config.AUTOCOMPLETE_TIMEOUT_SEC,
    )
    response.raise_for_status()
    xml_text = response.text
    if not is_autocomplete_xml(xml_text):
        raise AutocompleteResponseError("Google returned a non-suggestion page (probably rate limited)")
    suggestions = parse_autocomplete_xml(xml_text)
    cache.set(
        make_autocomplete_cache_key(query, gl=gl, hl=hl),
        {"xml": xml_text, "suggestions": suggestions},
        metadata={"endpoint": config.AUTOCOMPLETE_URL, "gl": gl, "hl": hl},
    )
    if delay_sec > 0:
        time.sleep(delay_sec)
    return suggestions, False


def _record_suggestions(
    *,
    suggestions: list[str],
    item: dict[str, str],
    dedup: dict[str, dict[str, Any]],
    blocked_seen: set[str],
    seed_top_hits: dict[tuple[str, str], list[str]],
    hop: int,
    raw_hits_per_seed: dict[tuple[str, str], int] | None = None,
    kept_hits_per_seed: dict[tuple[str, str], int] | None = None,
) -> None:
    """Filter suggestions with pre-SERP blocklist + stale-year check and merge into `dedup`."""
    query = item["query"]
    industry = item["industry"]
    seed = item["seed"]
    modifier = item["modifier"]
    seed_key = (industry, seed)

    if raw_hits_per_seed is not None:
        raw_hits_per_seed[seed_key] += len(suggestions)

    for suggestion in suggestions:
        if matches_blocklist(suggestion) or has_stale_year(suggestion):
            blocked_seen.add(suggestion)
            continue

        if kept_hits_per_seed is not None:
            kept_hits_per_seed[seed_key] += 1

        if suggestion not in dedup:
            dedup[suggestion] = {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": suggestion,
                "industry": industry,
                "seed": seed,
                "modifier": modifier,
                "hop": hop,
                "source_queries": [query],
            }
            if hop == 1:
                seed_top_hits[seed_key].append(suggestion)
        elif query not in dedup[suggestion]["source_queries"]:
            dedup[suggestion]["source_queries"].append(query)


def build_deep_queries(
    seed_top_hits: dict[tuple[str, str], list[str]],
    executed_queries: set[tuple[str, str]],
    top_limit: int = config.DEEP_TOP_SEEDS_LIMIT,
    platform_modifiers: list[str] | None = None,
) -> list[dict[str, str]]:
    """Generate 2nd-hop platform-modifier queries from the top harvested keywords per seed."""
    mods = platform_modifiers if platform_modifiers is not None else config.DEEP_PLATFORM_MODIFIERS
    deep_queries: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set(executed_queries)

    for (industry, seed), candidates in seed_top_hits.items():
        for base_kw in candidates[:top_limit]:
            for mod in mods:
                clean_mod = mod.strip().lower()
                if not clean_mod or clean_mod in base_kw:
                    continue
                query = f"{base_kw} {clean_mod}"
                if (industry, query) in seen:
                    continue
                seen.add((industry, query))
                deep_queries.append(
                    {
                        "query": query,
                        "industry": industry,
                        "seed": seed,
                        "modifier": clean_mod,
                    }
                )
    return deep_queries


def run_harvest(
    output_path: Path,
    cache_dir: Path | None = None,
    industry: str = "all",
    deep: bool = False,
    seeds: list[str] | None = None,
    modifiers: list[str] | None = None,
    session: requests.Session | None = None,
    delay_sec: float = config.AUTOCOMPLETE_DELAY_SEC,
    gl: str = config.DEFAULT_COUNTRY,
    hl: str = config.DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Harvest keywords, tolerating failed queries and never dropping earlier discoveries."""
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="autocomplete")
    seed_queries = build_seed_queries(industry=industry, seeds=seeds, modifiers=modifiers)
    http = session or requests.Session()

    dedup: dict[str, dict[str, Any]] = {}
    blocked_seen: set[str] = set()
    seed_top_hits: dict[tuple[str, str], list[str]] = defaultdict(list)
    raw_hits: dict[tuple[str, str], int] = defaultdict(int)
    kept_hits: dict[tuple[str, str], int] = defaultdict(int)
    failed_queries: list[str] = []
    failed_seeds: set[tuple[str, str]] = set()
    counts = {"cache_hits": 0, "network_calls": 0}
    consecutive_failures = 0

    def _run(items: list[dict[str, str]], hop: int) -> bool:
        """Run queries; return False once Google looks unreachable."""
        nonlocal consecutive_failures
        for item in items:
            try:
                suggestions, from_cache = fetch_autocomplete_suggestions(
                    query=item["query"], cache=cache, session=http, delay_sec=delay_sec, gl=gl, hl=hl
                )
            except (requests.RequestException, AutocompleteResponseError) as exc:
                failed_queries.append(item["query"])
                failed_seeds.add((item["industry"], item["seed"]))
                consecutive_failures += 1
                print(f"  [Harvest] '{item['query']}' failed: {exc}", flush=True)
                if consecutive_failures >= config.AUTOCOMPLETE_MAX_CONSECUTIVE_FAILURES:
                    return False
                continue
            if not from_cache:
                consecutive_failures = 0
            counts["cache_hits" if from_cache else "network_calls"] += 1
            _record_suggestions(
                suggestions=suggestions,
                item=item,
                dedup=dedup,
                blocked_seen=blocked_seen,
                seed_top_hits=seed_top_hits,
                hop=hop,
                raw_hits_per_seed=raw_hits,
                kept_hits_per_seed=kept_hits,
            )
        return True

    completed = _run(seed_queries, hop=1)
    deep_queries: list[dict[str, str]] = []
    if deep and completed:
        executed = {(q["industry"], q["query"]) for q in seed_queries}
        deep_queries = build_deep_queries(seed_top_hits=seed_top_hits, executed_queries=executed)
        completed = _run(deep_queries, hop=2)

    seed_keys = list(dict.fromkeys((q["industry"], q["seed"]) for q in seed_queries))
    empty_seeds = [
        {
            "industry": ind,
            "seed": seed,
            "reason": (
                "request_failed"
                if (ind, seed) in failed_seeds
                else "no_suggestions" if raw_hits[(ind, seed)] == 0 else "all_filtered"
            ),
        }
        for ind, seed in seed_keys
        if kept_hits[(ind, seed)] == 0
    ]

    merged = upsert_records(
        output_path,
        list_key="keywords",
        new_records=list(dedup.values()),
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    keywords = sorted(merged, key=lambda r: (str(r.get("industry") or "general"), r["keyword"]))
    payload: dict[str, Any] = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gl": gl,
        "hl": hl,
        "partial": not completed,
        "failed_queries": failed_queries,
        "deep_queries_executed": len(deep_queries),
        **counts,
        "junk_filtered_count": len(blocked_seen),
        "empty_seeds": empty_seeds,
        "found_this_run": len(dedup),
        "total_unique_keywords": len(keywords),
        "keywords": keywords,
    }
    atomic_write_json(output_path, payload)
    return payload
