"""Atomic JSON storage and industry-safe record merging helpers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def replace_with_retry(tmp_path: Path, path: Path, attempts: int = 6) -> None:
    """`os.replace` that waits out short Windows locks (OneDrive sync, antivirus)."""
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                tmp_path.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * 2**attempt)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via a PID-scoped temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    replace_with_retry(tmp_path, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically."""
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def load_json(path: Path, default: Any) -> Any:
    """Read JSON, returning `default` only when the file does not exist.

    A corrupt file raises: silently treating it as empty would overwrite real data.
    """
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{path} is corrupt ({exc}). Restore it from backups/ or delete it.") from exc


def _load_existing_items(existing_path: Path, list_key: str) -> list[dict[str, Any]]:
    existing_data = load_json(existing_path, {})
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
