"""Shared keyword filtering, stale-year, deduplication, and domain-matching helpers."""

from __future__ import annotations

import re
from datetime import datetime
from functools import lru_cache

import config

_YEAR_TOKEN_RE = re.compile(r"\b(20\d{2})\b")
_TAX_KEYWORD_RE = re.compile(
    r"\b(?:tax|taxes|irs|1099|w-?2|w-?4|fica|taxable|withholding)\b",
    flags=re.IGNORECASE,
)
_TRAILING_UNIT_RE = re.compile(
    r"^(?:\s*-\s*|\s+)(?:sq\s+)?([a-z]+)\b",
    flags=re.IGNORECASE,
)
_UNIT_TOKENS: set[str] = {
    "watt", "watts", "kw", "mw", "kwh", "wh", "mah", "ah",
    "volt", "volts", "amp", "amps", "hz", "khz", "mhz", "ghz",
    "ohm", "ohms", "joule", "joules", "cal", "kcal", "btu",
    "px", "pixel", "pixels", "dpi", "ppi", "rem", "em", "pt",
    "mm", "cm", "km", "ft", "yd", "mi", "inch", "inches", "foot", "feet",
    "yard", "yards", "mile", "miles", "sqft", "lb", "lbs", "pound", "pounds",
    "oz", "ounce", "ounces", "kg", "mg", "gram", "grams", "ton", "tons",
    "ml", "gal", "gallon", "gallons", "liter", "liters", "litre", "litres",
    "fps", "kbps", "mbps", "gbps", "kb", "mb", "gb", "tb", "byte", "bytes",
    "bit", "bits", "rpm", "lumen", "lumens", "kelvin", "lux", "db",
    "ms", "sec", "secs", "second", "seconds", "min", "mins", "minute", "minutes",
    "hr", "hrs", "hour", "hours", "day", "days",
    "token", "tokens", "word", "words", "char", "chars", "character", "characters",
    "ppm", "psi", "kpa", "mpa", "bar", "cfm", "gpm",
}
_FILLER_TOKENS: set[str] = {
    "a",
    "an",
    "the",
    "online",
    "free",
    "tool",
    "tools",
    "app",
    "apps",
}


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


def get_current_year() -> int:
    """Return current calendar year at runtime (patchable in tests)."""
    return datetime.now().year


def has_stale_year(text: str, current_year: int | None = None) -> bool:
    """Return True if `text` contains a stale 4-digit 20xx year.

    Allows `current_year - 1` for tax-related keywords (for prior-year filing season)
    and ignores 4-digit numbers immediately followed by measurement units (e.g. `2000 watt`).
    """
    if not text:
        return False
    year_limit = current_year if current_year is not None else get_current_year()
    min_allowed_year = year_limit - 1 if _TAX_KEYWORD_RE.search(text) else year_limit

    for match in _YEAR_TOKEN_RE.finditer(text):
        trailing = _TRAILING_UNIT_RE.match(text[match.end() :])
        if trailing:
            unit = trailing.group(1).lower()
            if unit in _UNIT_TOKENS:
                continue
        if int(match.group(1)) < min_allowed_year:
            return True
    return False


def _singularize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("es") and not token.endswith(("ss", "us", "is")):
        # Handle "taxes" -> "tax", "buzzes" -> "buzz", while keeping "sizes" -> "size" / "fees" -> "fee".
        if token.endswith(("xes", "ches", "shes")) or (
            token.endswith("zes") and not token.endswith(("izes", "azes", "ozes"))
        ):
            return token[:-2]
        return token[:-1]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def canonicalize_for_dedup(keyword: str) -> str:
    """Normalize plurals and filler words for near-duplicate keyword clustering."""
    raw_tokens = re.findall(r"[a-z0-9]+", keyword.lower())
    # First singularize, then strip filler tokens (keeping fallback if all stripped).
    normalized = [_singularize_token(tok) for tok in raw_tokens]
    core = [tok for tok in normalized if tok not in _FILLER_TOKENS]
    if not core:
        core = normalized
    return " ".join(core)


from urllib.parse import urlparse

_MULTI_LABEL_PUBLIC_SUFFIXES: set[str] = {
    "co.uk",
    "org.uk",
    "gov.uk",
    "ac.uk",
    "com.au",
    "net.au",
    "org.au",
    "co.nz",
    "co.jp",
    "com.br",
    "co.in",
}
_GENERIC_CORE_STRIP_WORDS: set[str] = {"online", "free", "tool", "tools", "app", "apps"}


def extract_root_domain(domain_or_url: str) -> str:
    """Extract normalized registrable root domain (e.g. `apps.irs.gov` -> `irs.gov`)."""
    raw = domain_or_url.strip().lower()
    if not raw:
        return ""
    if "://" in raw:
        raw = urlparse(raw).netloc.lower()
    host = raw.split("/")[0].split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return ""
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    last_two = ".".join(parts[-2:])
    if last_two in _MULTI_LABEL_PUBLIC_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def find_exact_match_domains(
    keyword: str,
    domains: list[str],
    *,
    top_n: int = 5,
) -> list[str]:
    """Return top-N root domains whose SLD stem exactly matches the query (EMD check)."""
    kw_tokens = re.findall(r"[a-z0-9]+", keyword.lower())
    if not kw_tokens:
        return []
    kw_full = "".join(kw_tokens)
    core_tokens = [t for t in kw_tokens if t not in _GENERIC_CORE_STRIP_WORDS]
    kw_core = "".join(core_tokens) if core_tokens else kw_full

    matched: list[str] = []
    for dom in domains[:top_n]:
        root = extract_root_domain(dom)
        if not root:
            continue
        stem = re.sub(r"[^a-z0-9]", "", root.split(".")[0].lower())
        if len(stem) >= 5 and stem in {kw_full, kw_core} and root not in matched:
            matched.append(root)
    return matched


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
