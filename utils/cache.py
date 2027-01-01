"""MD5-keyed JSON file-based disk cache for external API responses."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import config
from utils.storage import replace_with_retry

_UNSET = object()


def get_utc_now() -> datetime:
    """Return current UTC datetime (patchable in tests)."""
    return datetime.now(timezone.utc)


def canonicalize_key(query_key: Any) -> str:
    """Convert a string or JSON-serializable object into a canonical cache key string."""
    if isinstance(query_key, str):
        return query_key
    return json.dumps(query_key, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_md5(query_key: Any) -> str:
    """Compute a deterministic MD5 hex digest for a query or structured request."""
    canonical = canonicalize_key(query_key)
    return hashlib.md5(canonical.encode("utf-8")).hexdigest()


class DiskCache:
    """JSON disk cache storing responses under `cache_dir / namespace / <md5>.json`."""

    def __init__(
        self,
        cache_dir: Path,
        namespace: str = "",
        max_age_days: float | None | object = _UNSET,
    ) -> None:
        self.base_dir = Path(cache_dir)
        self.namespace = namespace.strip().strip("/\\")
        self.dir = self.base_dir / self.namespace if self.namespace else self.base_dir
        self.max_age_days: float | None = (
            config.get_cache_max_age_days(self.namespace)
            if max_age_days is _UNSET
            else max_age_days  # type: ignore[assignment]
        )

    def path_for(self, query_key: Any) -> Path:
        """Return the cache file path corresponding to `query_key`."""
        digest = compute_md5(query_key)
        return self.dir / f"{digest}.json"

    def _is_expired(
        self,
        payload: dict[str, Any],
        ttl_days: float | None,
        now: datetime | None = None,
    ) -> bool:
        if ttl_days is None or ttl_days <= 0:
            return False
        cached_at_raw = payload.get("cached_at")
        if not isinstance(cached_at_raw, str) or not cached_at_raw.strip():
            return True
        try:
            cached_dt = datetime.fromisoformat(cached_at_raw)
        except ValueError:
            return True
        if cached_dt.tzinfo is None:
            cached_dt = cached_dt.replace(tzinfo=timezone.utc)
        current_now = now if now is not None else get_utc_now()
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        return (current_now - cached_dt) > timedelta(days=float(ttl_days))

    def get_envelope(
        self,
        query_key: Any,
        *,
        max_age_days: float | None | object = _UNSET,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return the full cache envelope if present, valid, and not expired."""
        path = self.path_for(query_key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or "response" not in payload:
            return None
        ttl = self.max_age_days if max_age_days is _UNSET else max_age_days
        if self._is_expired(payload, ttl, now=now):  # type: ignore[arg-type]
            return None
        return payload

    def has(
        self,
        query_key: Any,
        *,
        max_age_days: float | None | object = _UNSET,
        now: datetime | None = None,
    ) -> bool:
        """Return True if a readable, unexpired JSON cache entry exists for `query_key`."""
        return self.get(query_key, max_age_days=max_age_days, now=now) is not None

    def get(
        self,
        query_key: Any,
        *,
        max_age_days: float | None | object = _UNSET,
        now: datetime | None = None,
    ) -> Any | None:
        """Return the cached response payload for `query_key`, or None on miss/expiry."""
        envelope = self.get_envelope(query_key, max_age_days=max_age_days, now=now)
        if envelope is not None:
            return envelope["response"]
        return None

    def set(
        self,
        query_key: Any,
        response: Any,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist `response` to disk under the MD5 key of `query_key`."""
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(query_key)
        record = {
            "md5": compute_md5(query_key),
            "query": query_key,
            "cached_at": get_utc_now().isoformat(),
            "metadata": metadata or {},
            "response": response,
        }
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        replace_with_retry(tmp_path, path)
        return path

