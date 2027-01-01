"""Shared keyword filtering, stale-year, deduplication, and domain-matching helpers."""

from __future__ import annotations

import re
from datetime import datetime
from functools import lru_cache
from urllib.parse import urlparse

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


_TOOL_WORD_RE = re.compile(
    r"\b(?:calculators?|calc|converters?|convert|generators?|checkers?|check|testers?|tests?|validators?|"
    r"formatters?|editors?|viewers?|parsers?|encoders?|decoders?|encode|decode|makers?|builders?|creators?|"
    r"estimators?|analy[sz]ers?|optimi[sz]ers?|compressors?|minifiers?|counters?|timers?|translators?|"
    r"simulators?|planners?|trackers?|lookup|finders?|visuali[sz]ers?|previewers?|preview|pickers?|scanners?|"
    r"debuggers?|unscramblers?|helpers?|comparison|resizers?|spinners?|diff|beautifiers?|graders?|solvers?)\b",
    flags=re.IGNORECASE,
)
_CONVERSION_RE = re.compile(r"^(?!(?:how|where|when|what|ways?|shipping|flights?|guide|introduction|intro|welcome|back|add|translate)\b)(?:\S+ ){1,2}to \S+(?: \S+)?$", re.IGNORECASE)


def has_tool_word(keyword: str) -> bool:
    """Return True if the keyword names a tool ("... calculator") or a conversion ("x to y")."""
    text = keyword.strip()
    return bool(_TOOL_WORD_RE.search(text) or _CONVERSION_RE.match(text))


_GUIDE_TITLE_RE = re.compile(r"^(?:how|what|why|when|best|top|\d+ best)\b", flags=re.IGNORECASE)


def title_names_same_tool(keyword: str, title: str) -> bool:
    """Return True if a page title offers the tool searched for ("1099 Tax Calculator 2026: ...")."""
    wanted = {_singularize_token(w.lower()) for w in _TOOL_WORD_RE.findall(keyword)}
    offered = {_singularize_token(w.lower()) for w in _TOOL_WORD_RE.findall(title)}
    return bool(wanted & offered) and not _GUIDE_TITLE_RE.match(title.strip())


def matches_blocklist(text: str) -> bool:
    """Return True for junk keywords; soft-blocked words are allowed next to a tool word."""
    clean = (text or "").strip()
    if not clean:
        return True
    hard = _compile_blocklist_regex(tuple(config.HARD_BLOCKLIST))
    soft = _compile_blocklist_regex(tuple(config.SOFT_BLOCKLIST))
    if hard is not None and hard.search(clean):
        return True
    return bool(soft is not None and soft.search(clean) and not _TOOL_WORD_RE.search(clean))


_UNIT = (
    r"(?:inch(?:es)?|in|cm|mm|centimet(?:er|re)s?|millimet(?:er|re)s?|feet|foot|ft|met(?:er|re)s?|miles?|"
    r"kilomet(?:er|re)s?|km|yards?|kg|kgs|kilos?|libras?|kilograms?|lbs?|pounds?|ounces?|oz|grams?|grammes?|lit(?:er|re)s?|"
    r"gallons?|ml|cups?|celsius|fahrenheit|f[ae]r[a-z]+|centigrade|centig|0z|c|f|mph|kph|acres?|hectares?|mb|gb|tb|kb|(?:kilo|mega|giga|tera)?bytes?|mbps|gbps)"
)
_UNIT_PAIR_RE = re.compile(rf"^{_UNIT} (?:to|in|into|and) {_UNIT}$")
_CONVERSION_FILLER_RE = re.compile(
    r"^\d+(?:\.\d+)? |\b(?:convert(?:er|ing|idor)?|transfer|conversions?|calculat(?:e|or)|changing|change|chart|degrees?|weight|height|from|of|for)\b"
)


_AUDIT_SYNONYMS = {
    "maker": "generator", "creator": "generator", "builder": "generator", "create": "generator",
    "finder": "solver", "helper": "solver", "checker": "test", "check": "test", "tester": "test",
    "ampere": "amp", "kw": "kilowatt", "w": "watt", "wattage": "watt", "hp": "horsepower",
    "compounding": "compound", "compounded": "compound", "int": "interest", "payroll": "paycheck", "financial": "finance",
}
_AUDIT_FILLER = {
    "to", "calculator", "calculate", "converter", "convert", "conversion", "counter", "for", "of", "in", "my", "best",
    "with", "and", "today", "solver",
}


def audit_key(keyword: str) -> str:
    """Name the page a keyword would need, so one credit covers every wording of it.

    "crossword finder" = "crossword helper"; "amp to kw" = "convert amps to kilowatts".
    """
    words = [_AUDIT_SYNONYMS.get(w, w) for w in canonicalize_for_dedup(keyword).split()]
    words = ["horsepower" if w == "horse" else w for w in words if w != "power"] if "horse" in words else words
    core = [w for w in words if w not in _AUDIT_FILLER] or words
    # Conversions keep their direction: Google ranks different pages for "px to rem" and "rem to px".
    return " to ".join(core) if "to" in words else " ".join(sorted(set(core)))


def is_google_native_tool(keyword: str) -> bool:
    """Return True if Google answers this search with its own built-in tool."""
    clean = " ".join(keyword.lower().split())
    if any(re.match(pattern, clean) for pattern in config.GOOGLE_NATIVE_TOOL_PATTERNS):
        return True
    # "1 inch to mm" and "conversion lbs to kg" get the same built-in converter as "inch to mm".
    return bool(_UNIT_PAIR_RE.match(" ".join(_CONVERSION_FILLER_RE.sub(" ", clean).split())))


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
    for suffix in config.SHARED_HOSTING_SUFFIXES:
        if host.endswith(f".{suffix}"):
            return ".".join(parts[-(suffix.count(".") + 2) :])
    if len(parts) <= 2:
        return ".".join(parts)
    last_two = ".".join(parts[-2:])
    if last_two in _MULTI_LABEL_PUBLIC_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def is_support_subdomain(domain: str) -> bool:
    """Return True for empty hosts and help/docs/blog style subdomains."""
    clean = domain.strip().lower().split(":")[0]
    clean = clean[4:] if clean.startswith("www.") else clean
    return not clean or clean.startswith(config.SITEMAP_SKIP_SUBDOMAIN_PREFIXES)
