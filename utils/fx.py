"""Currency conversion to USD, using free European Central Bank reference rates."""

from __future__ import annotations

from pathlib import Path

import requests

import config
from utils.cache import DiskCache

_USD_NAMES = {"", "USD", "$", "US$"}


def get_fx_to_usd(
    currency: str | None,
    cache_dir: Path | None = None,
    session: requests.Session | None = None,
) -> tuple[float | None, str]:
    """Return `(rate, source)`; source is `usd`, `ecb`, `fallback`, or `unknown`."""
    code = (currency or "").strip().upper()
    if code in _USD_NAMES:
        return 1.0, "usd"
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="fx")
    cached = cache.get(code)
    if isinstance(cached, (int, float)) and cached > 0:
        return float(cached), "ecb"
    try:
        response = (session or requests).get(
            config.FX_URL, params={"base": code, "symbols": "USD"}, timeout=10
        )
        response.raise_for_status()
        rate = float(response.json()["rates"]["USD"])
        if rate > 0:
            cache.set(code, rate)
            return rate, "ecb"
    except (requests.RequestException, KeyError, TypeError, ValueError):
        pass
    if code in config.FALLBACK_FX_TO_USD:
        return config.FALLBACK_FX_TO_USD[code], "fallback"
    return None, "unknown"
