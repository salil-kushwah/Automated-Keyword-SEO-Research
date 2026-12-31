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


def upsert_records(
    existing_path: Path,
    *,
    list_key: str,
    new_records: list[dict[str, Any]],
    key_field: str = "keyword",
) -> list[dict[str, Any]]:
    """Upsert `new_records` into `existing_path[list_key]` without dropping unreached rows."""
    existing_items = _load_existing_items(existing_path, list_key=list_key)
    by_key: dict[str, dict[str, Any]] = {}
    for item in existing_items:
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
) -> list[dict[str, Any]]:
    """Merge industry records safely: partial runs upsert without dropping unreached rows."""
    if partial:
        return upsert_records(
            existing_path,
            list_key=list_key,
            new_records=new_records,
            key_field=key_field,
        )
    if industry == "all" or not existing_path.exists():
        return list(new_records)

    existing_items = _load_existing_items(existing_path, list_key=list_key)
    preserved = [
        item
        for item in existing_items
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
