"""Domain strength from the free Tranco top-1M popularity list."""

from __future__ import annotations

import io
import math
import os
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path

import requests

import config
from utils.filters import extract_root_domain
from utils.storage import replace_with_retry


class DomainRanks:
    """Popularity rank per root domain; a missing domain is outside the top million."""

    def __init__(self, ranks: dict[str, int]) -> None:
        self._ranks = ranks

    def rank(self, domain: str) -> int | None:
        return self._ranks.get(extract_root_domain(domain))

    def strength(self, domain: str) -> float:
        return rank_to_strength(self.rank(domain))

    def is_weak(self, domain: str) -> bool:
        rank = self.rank(domain)
        return rank is None or rank > config.WEAK_SITE_MIN_RANK


def rank_to_strength(rank: int | None) -> float:
    """Map a rank to 0-100 on a log scale (top 1,000 = 100, 1,000,000 = 30)."""
    if rank is None:
        return config.UNLISTED_DOMAIN_STRENGTH
    return round(max(30.0, min(100.0, 100.0 - 23.33 * (math.log10(max(1, rank)) - 3.0))), 1)


def _download(path: Path, session: requests.Session | None) -> None:
    response = (session or requests).get(config.TRANCO_URL, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        data = archive.read(archive.namelist()[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    replace_with_retry(tmp, path)


def load_domain_ranks(
    domains: Iterable[str],
    cache_dir: Path | None = None,
    session: requests.Session | None = None,
) -> DomainRanks:
    """Return ranks for `domains`, downloading the list when missing or a month old."""
    path = Path(cache_dir or config.CACHE_DIR) / "tranco" / "top-1m.csv"
    max_age = config.TRANCO_MAX_AGE_DAYS * 86_400
    if not path.exists() or time.time() - path.stat().st_mtime > max_age:
        try:
            _download(path, session)
        except (requests.RequestException, zipfile.BadZipFile) as exc:
            if not path.exists():
                raise RuntimeError(
                    f"Could not download the domain popularity list from {config.TRANCO_URL}: {exc}. "
                    "Difficulty cannot be measured without it."
                ) from exc
            print(f"[Domain ranks] Refresh failed, using the existing list: {exc}", flush=True)

    wanted = {extract_root_domain(d) for d in domains}
    wanted.discard("")
    ranks: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rank, _, domain = line.strip().partition(",")
            if domain in wanted:
                ranks[domain] = int(rank)
    return DomainRanks(ranks)
