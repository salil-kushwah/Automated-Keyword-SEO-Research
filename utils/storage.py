"""Atomic JSON storage and industry-safe record merging helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via a PID-scoped temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_existing_items(existing_path: Path, list_key: str) -> list[dict[str, Any]]:
    if not existing_path.exists():
        return []
    try:
        existing_data = json.loads(existing_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = (
        list(existing_data.get(list_key, []))
        if isinstance(existing_data, dict)
        else list(existing_data)
    )
    return [item for item in items if isinstance(item, dict)]


def filter_compatible_records(
    records: list[dict[str, Any]],
    expected_schema_version: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Keep only records matching `expected_schema_version`; return `(kept, excluded_count)`."""
    if expected_schema_version is None:
        return list(records), 0
    kept = [rec for rec in records if rec.get("schema_version") == expected_schema_version]
    return kept, len(records) - len(kept)


def upsert_records(
    existing_path: Path,
    *,
    list_key: str,
    new_records: list[dict[str, Any]],
    key_field: str = "keyword",
    expected_schema_version: int | None = None,
) -> list[dict[str, Any]]:
    """Upsert `new_records` into `existing_path[list_key]`, dropping outdated schema rows."""
    existing_items = _load_existing_items(existing_path, list_key=list_key)
    compatible_existing, excluded = filter_compatible_records(
        existing_items, expected_schema_version=expected_schema_version
    )
    if excluded > 0:
        print(
            f"[Storage] Excluded {excluded} outdated record(s) from {existing_path.name} "
            f"(expected schema_version={expected_schema_version}).",
            flush=True,
        )
    by_key: dict[str, dict[str, Any]] = {}
    for item in compatible_existing:
        k = str(item.get(key_field) or "").strip().lower()
        if k:
            by_key[k] = item
    for item in new_records:
        k = str(item.get(key_field) or "").strip().lower()
        if k:
            by_key[k] = item
    return list(by_key.values())


def merge_industry_records(
    existing_path: Path,
    *,
    list_key: str,
    new_records: list[dict[str, Any]],
    industry: str,
    key_field: str = "keyword",
    partial: bool = False,
    expected_schema_version: int | None = None,
) -> list[dict[str, Any]]:
    """Merge industry records safely while dropping outdated schema rows."""
    if partial:
        return upsert_records(
            existing_path,
            list_key=list_key,
            new_records=new_records,
            key_field=key_field,
            expected_schema_version=expected_schema_version,
        )
    if industry == "all" or not existing_path.exists():
        return list(new_records)

    existing_items = _load_existing_items(existing_path, list_key=list_key)
    compatible_existing, excluded = filter_compatible_records(
        existing_items, expected_schema_version=expected_schema_version
    )
    if excluded > 0:
        print(
            f"[Storage] Excluded {excluded} outdated record(s) from {existing_path.name} "
            f"(expected schema_version={expected_schema_version}).",
            flush=True,
        )
    preserved = [
        item
        for item in compatible_existing
        if str(item.get("industry") or "general") != industry
    ]

    by_key: dict[str, dict[str, Any]] = {}
    for item in preserved:
        k = str(item.get(key_field) or "").strip().lower()
        if k:
            by_key[k] = item
    for item in new_records:
        k = str(item.get(key_field) or "").strip().lower()
        if k:
            by_key[k] = item

    return list(by_key.values())
