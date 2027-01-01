"""Build the keyword pool and hand keywords without volume to Google Keyword Planner."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import config
from pipeline.triage import triage_keywords
from utils.filters import canonicalize_for_dedup, has_stale_year, has_tool_word, matches_blocklist
from utils.gkp import load_gkp_lookup, load_gkp_metrics, normalize_gkp_keyword
from utils.storage import atomic_write_text, filter_compatible_records, load_json


def load_audited(workspace: config.Workspace) -> list[dict[str, Any]]:
    """Load current-schema audited keywords."""
    rows = load_json(workspace.audited, {}).get("opportunities", [])
    kept, _ = filter_compatible_records(rows, expected_schema_version=config.DATA_SCHEMA_VERSION)
    return kept


def _is_usable(keyword: str) -> bool:
    return (
        len(keyword) <= config.GKP_MAX_CHARS
        and 2 <= len(keyword.split()) <= config.GKP_MAX_WORDS
        and not matches_blocklist(keyword)
        and not has_stale_year(keyword)
    )


def load_keyword_pool(
    workspace: config.Workspace, industry: str = "all", too_hard: frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """Merge every discovery source into one clean, unique keyword list.

    Related searches of `too_hard` keywords are left out: giant sites usually own those too.

    Filters run here on every load, so a rule change also applies to keywords found earlier.
    """
    audited = load_audited(workspace)
    found: list[tuple[str, str, str]] = []  # keyword, industry, source
    for row in load_json(workspace.raw_keywords, {}).get("keywords", []):
        found.append((row["keyword"], str(row.get("industry") or "general"), "autocomplete"))
    for row in audited:
        found.append((row["keyword"], str(row.get("industry") or "general"), "audited"))
    for row in audited:
        audit = row.get("audit") or {}
        if normalize_gkp_keyword(row["keyword"]) in too_hard:
            continue
        if not audit.get("has_clear_tool_intent") or audit.get("is_navigational"):
            continue
        for related in row.get("related_searches") or []:
            found.append((related, str(row.get("industry") or "general"), "related_search"))
    for row in load_json(workspace.sitemap_keywords, {}).get("keywords", []):
        # Page slugs are noisy, so they must name a tool.
        if has_tool_word(row["keyword"]):
            found.append((row["keyword"], str(row.get("industry") or "general"), "sitemap"))

    for keyword, entry in load_gkp_metrics(workspace.gkp).items():
        # Keyword Planner's own ideas (from "Start with a website") arrive with volume but no topic.
        volume = volume_range(entry)
        if volume and volume[0] >= config.MIN_MONTHLY_SEARCHES and has_tool_word(keyword):
            found.append((keyword, "general", "planner"))

    pool: dict[str, dict[str, Any]] = {}
    for raw, ind, source in found:
        keyword = normalize_gkp_keyword(raw)
        if keyword in pool or (industry != "all" and ind != industry) or not _is_usable(keyword):
            continue
        pool[keyword] = {"keyword": keyword, "industry": ind, "source": source}
    return list(pool.values())


def group_by_canonical(pool: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group trivial variants ("x calculator" / "x calculators online free")."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in pool:
        groups.setdefault(canonicalize_for_dedup(item["keyword"]), []).append(item)
    return groups


def keywords_needing_volume(
    workspace: config.Workspace, industry: str = "all", too_hard: frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """Return one representative per variant group that Keyword Planner has not been asked about."""
    gkp = load_gkp_lookup(workspace.gkp)
    missing = []
    for members in group_by_canonical(load_keyword_pool(workspace, industry, too_hard)).values():
        if any(gkp.get(m["keyword"]) is not None for m in members):
            continue
        missing.append(min(members, key=lambda m: (len(m["keyword"]), m["keyword"])))
    return sorted(missing, key=lambda m: (not has_tool_word(m["keyword"]), m["industry"], m["keyword"]))


def export_gkp_batches(
    workspace: config.Workspace, industry: str = "all", too_hard: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Write paste-ready keyword lists (one per line) and remove outdated ones."""
    missing = keywords_needing_volume(workspace, industry, too_hard)
    # Phrases without a tool word are mostly junk; only keep those Gemini does not reject.
    unclear = {m["keyword"]: m["industry"] for m in missing if not has_tool_word(m["keyword"])}
    labels = triage_keywords(unclear)
    dropped = {k for k, v in labels.items() if not v["is_tool_query"] and v["triage_source"] == "gemini"}
    missing = [m for m in missing if m["keyword"] not in dropped]
    folder = workspace.gkp_batches
    for old in folder.glob("batch_*.txt") if folder.exists() else []:
        old.unlink()
    files: list[Path] = []
    for start in range(0, len(missing), config.GKP_BATCH_SIZE):
        path = folder / f"batch_{len(files) + 1:02d}.txt"
        chunk = missing[start : start + config.GKP_BATCH_SIZE]
        atomic_write_text(path, "\n".join(item["keyword"] for item in chunk) + "\n")
        files.append(path)
    return {
        "missing_count": len(missing),
        "dropped_as_not_tools": len(dropped),
        "files": [str(f) for f in files],
        "by_industry": dict(Counter(item["industry"] for item in missing)),
    }


def volume_range(entry: dict[str, Any] | None) -> tuple[int, int, int] | None:
    """Return `(low, likely, high)` monthly searches, or None when unknown."""
    if not entry or entry.get("monthly_searches") is None:
        return None
    likely = int(entry["monthly_searches"])
    low = entry.get("monthly_searches_min")
    high = entry.get("monthly_searches_max")
    return (likely if low is None else int(low), likely, likely if high is None else int(high))
