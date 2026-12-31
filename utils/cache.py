"""MD5-keyed JSON file-based disk cache for external API responses."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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

    def __init__(self, cache_dir: Path, namespace: str = "") -> None:
        self.base_dir = Path(cache_dir)
        self.namespace = namespace.strip().strip("/\\")
        self.dir = self.base_dir / self.namespace if self.namespace else self.base_dir

    def path_for(self, query_key: Any) -> Path:
        """Return the cache file path corresponding to `query_key`."""
        digest = compute_md5(query_key)
        return self.dir / f"{digest}.json"

    def has(self, query_key: Any) -> bool:
        """Return True if a readable JSON cache entry exists for `query_key`."""
        return self.get(query_key) is not None

    def get(self, query_key: Any) -> Any | None:
        """Return the cached response payload for `query_key`, or None on cache miss."""
        path = self.path_for(query_key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if isinstance(payload, dict) and "response" in payload:
            return payload["response"]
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
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "response": response,
        }
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
        return path

