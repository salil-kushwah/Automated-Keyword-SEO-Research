"""Shared keyword filtering and domain-matching helpers."""

from __future__ import annotations

import re
from functools import lru_cache

import config


@lru_cache(maxsize=16)
def _compile_blocklist_regex(patterns_tuple: tuple[str, ...]) -> re.Pattern[str] | None:
    cleaned = [p.strip().lower() for p in patterns_tuple if p and p.strip()]
    if not cleaned:
        return None
    joined = "|".join(re.escape(p) for p in cleaned)
    return re.compile(rf"\b(?:{joined})\b", flags=re.IGNORECASE)


def matches_blocklist(
    text: str,
    patterns: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True if `text` matches any pre-SERP junk blocklist pattern."""
    if not text or not text.strip():
        return True
    active_patterns = tuple(patterns) if patterns is not None else tuple(config.PRE_SERP_BLOCKLIST_PATTERNS)
    regex = _compile_blocklist_regex(active_patterns)
    if regex is None:
        return False
    return bool(regex.search(text.strip()))


def is_skipped_domain(
    domain: str,
    skip_domains: set[str] | frozenset[str] | None = None,
    skip_prefixes: tuple[str, ...] | None = None,
) -> bool:
    """Return True if `domain` is a major platform or help/support/docs subdomain."""
    clean = domain.strip().lower().split(":")[0]
    if clean.startswith("www."):
        clean = clean[4:]
    if not clean:
        return True
    prefixes = skip_prefixes if skip_prefixes is not None else config.SITEMAP_SKIP_SUBDOMAIN_PREFIXES
    if any(clean.startswith(prefix) for prefix in prefixes):
        return True
    blocked = skip_domains if skip_domains is not None else config.SITEMAP_SKIP_DOMAINS
    return any(clean == d or clean.endswith(f".{d}") for d in blocked)

