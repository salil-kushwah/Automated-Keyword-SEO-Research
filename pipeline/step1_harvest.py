"""Stage 1: Harvest micro-tool keyword candidates from Google Autocomplete."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

import config
from utils.cache import DiskCache


def build_seed_queries(
    seeds: list[str] | None = None,
    modifiers: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build seed + modifier query pairs for Google Autocomplete."""
    seed_list = seeds if seeds is not None else config.SEED_NICHES
    modifier_list = modifiers if modifiers is not None else config.INTENT_MODIFIERS

    queries: list[dict[str, str]] = []
    seen: set[str] = set()
    for seed in seed_list:
        clean_seed = seed.strip()
        if not clean_seed:
            continue
        for modifier in modifier_list:
            clean_mod = modifier.strip()
            if not clean_mod:
                continue
            query = f"{clean_seed} {clean_mod}".lower()
            if query in seen:
                continue
            seen.add(query)
            queries.append(
                {
                    "query": query,
                    "seed": clean_seed.lower(),
                    "modifier": clean_mod.lower(),
                }
            )
    return queries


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


def fetch_autocomplete_suggestions(
    query: str,
    cache: DiskCache,
    session: requests.Session | None = None,
    delay_sec: float = config.AUTOCOMPLETE_DELAY_SEC,
) -> tuple[list[str], bool]:
    """Fetch Google Autocomplete suggestions for `query`, using MD5 disk cache.

    Returns a tuple of `(suggestions, from_cache)`.
    """
    cached = cache.get(query)
    if cached is not None:
        if isinstance(cached, str):
            return parse_autocomplete_xml(cached), True
        if isinstance(cached, dict) and isinstance(cached.get("xml"), str):
            return parse_autocomplete_xml(cached["xml"]), True
        if isinstance(cached, list):
            return [str(item).strip().lower() for item in cached if str(item).strip()], True

    http = session or requests.Session()
    params = {
        "output": "toolbar",
        "gl": config.AUTOCOMPLETE_GL,
        "hl": config.AUTOCOMPLETE_HL,
        "q": query,
    }
    response = http.get(
        config.AUTOCOMPLETE_URL,
        params=params,
        timeout=config.AUTOCOMPLETE_TIMEOUT_SEC,
    )
    response.raise_for_status()
    xml_text = response.text
    suggestions = parse_autocomplete_xml(xml_text)
    cache.set(
        query,
        {"xml": xml_text, "suggestions": suggestions},
        metadata={"endpoint": config.AUTOCOMPLETE_URL, "gl": config.AUTOCOMPLETE_GL},
    )
    if delay_sec > 0:
        time.sleep(delay_sec)
    return suggestions, False


def run_harvest(
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    seeds: list[str] | None = None,
    modifiers: list[str] | None = None,
    session: requests.Session | None = None,
    delay_sec: float = config.AUTOCOMPLETE_DELAY_SEC,
) -> dict[str, Any]:
    """Run Stage 1 harvesting and write deduplicated candidates to JSON."""
    out_file = Path(output_path or config.RAW_KEYWORDS_PATH)
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="autocomplete")
    seed_queries = build_seed_queries(seeds=seeds, modifiers=modifiers)

    http = session or requests.Session()
    dedup: dict[str, dict[str, Any]] = {}
    cache_hits = 0
    network_calls = 0

    for item in seed_queries:
        query = item["query"]
        suggestions, from_cache = fetch_autocomplete_suggestions(
            query=query,
            cache=cache,
            session=http,
            delay_sec=delay_sec,
        )
        if from_cache:
            cache_hits += 1
        else:
            network_calls += 1

        for suggestion in suggestions:
            if suggestion not in dedup:
                dedup[suggestion] = {
                    "keyword": suggestion,
                    "seed": item["seed"],
                    "modifier": item["modifier"],
                    "source_queries": [query],
                }
            elif query not in dedup[suggestion]["source_queries"]:
                dedup[suggestion]["source_queries"].append(query)

    keywords = sorted(dedup.values(), key=lambda row: row["keyword"])
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_seed_queries": len(seed_queries),
        "cache_hits": cache_hits,
        "network_calls": network_calls,
        "total_unique_keywords": len(keywords),
        "keywords": keywords,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload

