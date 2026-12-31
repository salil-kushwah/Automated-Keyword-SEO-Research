"""Central configuration for the 100% free multi-industry SEO micro-tool research pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Directories and artifact paths
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "output"
API_KEYS_PATH = BASE_DIR / "api keys.txt"

# Schema version for persisted keyword/opportunity artifacts (excludes older/unversioned rows on rerun/ranking).
DATA_SCHEMA_VERSION = 2

# Per-source disk cache max age in days (`None` disables TTL expiry).
CACHE_MAX_AGE_DAYS: dict[str, int | None] = {
    "autocomplete": 30,
    "trends": 14,
    "serper": 14,
    "gemini": 30,
    "sitemaps": 30,
    "blueprint": 30,
}


def get_cache_max_age_days(namespace: str) -> float | None:
    """Return configured max cache age in days for `namespace`, or None if unrestricted."""
    clean = namespace.strip().strip("/\\")
    return CACHE_MAX_AGE_DAYS.get(clean)

RAW_KEYWORDS_PATH = DATA_DIR / "1_raw_keywords.json"
TREND_FILTERED_PATH = DATA_DIR / "2_trend_filtered.json"
AUDITED_OPPORTUNITIES_PATH = DATA_DIR / "3_audited_opportunities.json"
WAVE2_RELATED_KEYWORDS_PATH = DATA_DIR / "3b_wave2_related_keywords.json"
SITEMAP_KEYWORDS_PATH = DATA_DIR / "3c_sitemap_keywords.json"
WAVE2_MERGED_KEYWORDS_PATH = DATA_DIR / "3d_wave2_merged_keywords.json"
WAVE2_TREND_FILTERED_PATH = DATA_DIR / "2_wave2_trend_filtered.json"
WAVE2_AUDITED_OPPORTUNITIES_PATH = DATA_DIR / "3_wave2_audited_opportunities.json"
GKP_IMPORTED_PATH = DATA_DIR / "gkp_keywords.json"
WINNING_TOOLS_CSV_PATH = OUTPUT_DIR / "winning_tools.csv"
SITE_BLUEPRINT_MD_PATH = OUTPUT_DIR / "site_blueprint.md"

# Stage 1: Multi-industry discovery niches, per-industry Trends benchmarks,
# and configured RPM assumptions (business heuristic per industry, NOT measured ad RPM).
INDUSTRY_CONFIGS: dict[str, dict[str, Any]] = {
    "dev_ai": {
        "benchmark": "regex tester",
        "rpm_tier": "High",
        "seeds": [
            "llm token",
            "jwt",
            "cron expression",
            "yaml to json",
            "json schema",
            "base64",
            "sql formatter",
            "diff checker",
        ],
    },
    "infra_dns": {
        "benchmark": "dns lookup",
        "rpm_tier": "High",
        "seeds": [
            "dmarc",
            "spf record",
            "dkim",
            "http redirect",
            "ssl expiry",
            "email header",
            "robots txt",
            "sitemap validator",
        ],
    },
    "fintech_freelance": {
        "benchmark": "paypal fee calculator",
        "rpm_tier": "High",
        "seeds": [
            "stripe fee",
            "paypal fee",
            "upwork fee",
            "fiverr fee",
            "wise fee",
            "freelance hourly rate",
            "quarterly tax",
            "invoice generator",
        ],
    },
    "ecommerce_shipping": {
        "benchmark": "paypal fee calculator",
        "rpm_tier": "High",
        "seeds": [
            "etsy fee",
            "shopify profit",
            "fba fee",
            "tiktok shop fee",
            "dimensional weight",
            "shipping box",
            "wholesale margin",
            "sku generator",
        ],
    },
    "realestate_finance": {
        "benchmark": "cap rate calculator",
        "rpm_tier": "High",
        "seeds": [
            "cap rate",
            "dscr loan",
            "mortgage prepayment",
            "rent vs buy",
            "apr to apy",
            "cash on cash return",
            "saas churn",
            "roas break even",
        ],
    },
    "marketing_seo": {
        "benchmark": "utm builder",
        "rpm_tier": "High",
        "seeds": [
            "utm builder",
            "ab test significance",
            "schema markup",
            "open graph preview",
            "meta tag",
            "keyword density",
            "hreflang",
            "canonical tag",
        ],
    },
    "trades_diy": {
        "benchmark": "concrete calculator",
        "rpm_tier": "Medium",
        "seeds": [
            "concrete yard",
            "tile grout",
            "btu room",
            "solar panel sizing",
            "battery amp hour",
            "wire gauge",
            "paint coverage",
            "board foot",
        ],
    },
    "design_3dprint": {
        "benchmark": "aspect ratio calculator",
        "rpm_tier": "Medium",
        "seeds": [
            "filament cost",
            "print dpi",
            "bleed margin",
            "wcag contrast",
            "tailwind color",
            "svg optimizer",
            "px to rem",
            "3d print time",
        ],
    },
    "audio_video": {
        "benchmark": "paypal fee calculator",
        "rpm_tier": "Low",
        "seeds": [
            "bpm to ms",
            "delay time",
            "midi to frequency",
            "audio file size",
            "video bitrate",
            "lufs loudness",
            "podcast length",
            "subtitles sync",
        ],
    },
}

INTENT_MODIFIERS: list[str] = [
    "converter",
    "calculator",
    "checker",
    "generator",
    "without upload",
    "bulk",
    "online free",
]

DEEP_PLATFORM_MODIFIERS: list[str] = [
    "for shopify",
    "for wordpress",
    "for mac",
    "for windows",
    "without upload",
    "bulk",
    "api",
]
DEEP_TOP_SEEDS_LIMIT = 3

PRE_SERP_BLOCKLIST_PATTERNS: list[str] = [
    "review",
    "reviews",
    "login",
    "sign in",
    "pricing",
    "not working",
    "not uploading",
    "error",
    "fix",
    "meaning",
    "what is",
    "definition",
    "tutorial",
    "course",
    "reddit",
    "download app",
    "apk",
    "crack",
    "jobs",
    "salary",
]

AUTOCOMPLETE_URL = "https://google.com/complete/search"
DEFAULT_COUNTRY = os.getenv("SEO_COUNTRY", "us").strip().lower() or "us"
DEFAULT_LANGUAGE = os.getenv("SEO_LANGUAGE", "en").strip().lower() or "en"
AUTOCOMPLETE_GL = DEFAULT_COUNTRY
AUTOCOMPLETE_HL = DEFAULT_LANGUAGE
AUTOCOMPLETE_TIMEOUT_SEC = 10
AUTOCOMPLETE_DELAY_SEC = 0.5

# Stage 2: Google Trends demand & 52w-vs-52w trend filtering
TRENDS_TIMEFRAME = "today 5-y"
TRENDS_GEO = DEFAULT_COUNTRY.upper()
TRENDS_HL = (
    DEFAULT_LANGUAGE
    if "-" in DEFAULT_LANGUAGE
    else f"{DEFAULT_LANGUAGE}-{DEFAULT_COUNTRY.upper()}"
)
TRENDS_TZ = 360
TRENDS_BATCH_SIZE = 4
DEFAULT_TRENDS_BENCHMARK = "regex tester"
TRENDS_GLOBAL_ANCHOR = "regex tester"
TRENDS_MIN_RELIABLE_ANCHOR_AVG = 10.0
TRENDS_MIN_RELIABLE_BENCHMARK_AVG = 10.0
TRENDS_ANCHOR_BRIDGE_TERMS: list[str] = [
    "paypal fee calculator",
    "json formatter",
    "percentage calculator",
    "loan calculator",
]
TRENDS_DELAY_SEC = 2.0
TRENDS_MAX_RETRIES = 4
TRENDS_BACKOFF_BASE_SEC = 4.0
MIN_AVG_INTEREST = 0.01
MIN_BUILD_INTEREST = 5.0
MIN_BUILD_MONTHLY_SEARCHES = 100
TRENDS_RESCUE_PASSES = 1
TRENDS_MASKED_SIBLING_PEAK = 75.0
TREND_RECENT_WEEKS = 52
TREND_PREV_WEEKS = 52
TREND_MIN_NONZERO_WEEKS = 26
TREND_SLOPE_CHANGE_THRESHOLD = 0.20

# Stage 3: Serper.dev + Gemini SERP audit
SERPER_URL = "https://google.serper.dev/search"
SERPER_GL = DEFAULT_COUNTRY
SERPER_HL = DEFAULT_LANGUAGE
SERPER_NUM_RESULTS = 10
SERPER_TIMEOUT_SEC = 15
MAX_SERP_CANDIDATES_PER_INDUSTRY = 25
SERP_DOMINANT_ROOT_THRESHOLD = 3
# Use gemini-3.5-flash-lite with automatic daily-quota fallback.
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS: list[str] = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
GEMINI_DELAY_SEC = 4.0

MIN_BUILD_COMPETITION_SCORE = 3.5

# Deterministic competition scoring weights by SERP result category (Item 3 & 12)
CATEGORY_WEAKNESS_WEIGHTS: dict[str, float] = {
    "forum": 10.0,
    "article": 7.5,
    "other": 6.0,
    "app_store": 5.5,
    "small_site_tool": 5.0,
    "official_page": 2.5,
    "big_site_tool": 1.0,
}

# Major incumbent calculator, utility, dev-doc, and corporate authority domains.
BIG_TOOL_DOMAINS: set[str] = {
    "omnicalculator.com",
    "calculatorsoup.com",
    "calculator.net",
    "rapidtables.com",
    "convertunits.com",
    "unitconverters.net",
    "inchcalculator.com",
    "desmos.com",
    "wolframalpha.com",
    "timeanddate.com",
    "canva.com",
    "adobe.com",
    "ilovepdf.com",
    "smallpdf.com",
    "w3schools.com",
    "developer.mozilla.org",
    "mozilla.org",
    "geeksforgeeks.org",
    "learn.microsoft.com",
    "microsoft.com",
    "apple.com",
    "openai.com",
    "anthropic.com",
    "github.com",
    "wikipedia.org",
    "developers.google.com",
    "google.com",
    "regex101.com",
    "regexr.com",
    "jsonlint.com",
    "jwt.io",
    "mxtoolbox.com",
    "dnschecker.org",
    "whatsmydns.net",
    "ssllabs.com",
    "crontab.guru",
    "easydmarc.com",
    "dmarcian.com",
    "powerdmarc.com",
    "freeformatter.com",
    "cloudflare.com",
    "stripe.com",
    "paypal.com",
    "shopify.com",
    "wise.com",
    "etsy.com",
    "ebay.com",
    "amazon.com",
    "nerdwallet.com",
    "bankrate.com",
    "smartasset.com",
    "zillow.com",
    "nytimes.com",
    "forbes.com",
    "wsj.com",
    "bloomberg.com",
    "cnbc.com",
    "investopedia.com",
    "irs.gov",
    "hrblock.com",
    "usps.com",
    "fedex.com",
    "ups.com",
    "hubspot.com",
    "semrush.com",
    "ahrefs.com",
    "moz.com",
    "mailchimp.com",
    "zapier.com",
    "homedepot.com",
    "lowes.com",
    "webaim.org",
    "w3.org",
    "oracle.com",
    "salesforce.com",
}

AUTHORITY_TLD_SUFFIXES: tuple[str, ...] = (
    ".gov",
    ".mil",
    ".edu",
    ".gov.uk",
    ".ac.uk",
)

MAJOR_PLATFORM_DOMAINS: set[str] = {
    "reddit.com",
    "quora.com",
    "stackoverflow.com",
    "stackexchange.com",
    "superuser.com",
    "serverfault.com",
    "askubuntu.com",
    "medium.com",
    "youtube.com",
    "linkedin.com",
    "facebook.com",
    "x.com",
    "twitter.com",
    "tiktok.com",
    "pinterest.com",
    "capterra.com",
    "g2.com",
}

CATEGORY_WEAKNESS_WEIGHTS_BY_TIER: dict[str, dict[str, float]] = {
    "indie": CATEGORY_WEAKNESS_WEIGHTS,
    "major_platform": {
        "forum": 6.5,
        "article": 5.0,
        "other": 4.5,
        "app_store": 5.0,
        "small_site_tool": 3.5,
        "official_page": 2.0,
        "big_site_tool": 1.0,
    },
    "authority": {
        "forum": 5.0,
        "article": 2.5,
        "other": 2.5,
        "app_store": 4.0,
        "small_site_tool": 1.0,
        "official_page": 1.5,
        "big_site_tool": 1.0,
    },
}


def _clean_domain(domain: str) -> str:
    clean = domain.strip().lower().split(":")[0]
    return clean[4:] if clean.startswith("www.") else clean


def _matches_domain_set(clean_domain: str, domain_set: set[str]) -> bool:
    if not clean_domain:
        return False
    return any(clean_domain == d or clean_domain.endswith(f".{d}") for d in domain_set)


def is_big_tool_domain(domain: str) -> bool:
    """Return True if `domain` belongs to `BIG_TOOL_DOMAINS` or an authority gov/edu TLD."""
    clean = _clean_domain(domain)
    if not clean:
        return False
    if any(clean.endswith(suffix) for suffix in AUTHORITY_TLD_SUFFIXES):
        return True
    return _matches_domain_set(clean, BIG_TOOL_DOMAINS)


def get_domain_strength_tier(domain: str) -> str:
    """Classify domain strength into `'authority'`, `'major_platform'`, or `'indie'`."""
    clean = _clean_domain(domain)
    if not clean:
        return "indie"
    if is_big_tool_domain(clean):
        return "authority"
    if _matches_domain_set(clean, MAJOR_PLATFORM_DOMAINS):
        return "major_platform"
    return "indie"


def get_category_weakness_score(category: str, domain: str = "") -> float:
    """Return competition weakness score adjusted for both result category and domain strength."""
    tier = get_domain_strength_tier(domain)
    tier_weights = CATEGORY_WEAKNESS_WEIGHTS_BY_TIER.get(tier, CATEGORY_WEAKNESS_WEIGHTS)
    default_score = CATEGORY_WEAKNESS_WEIGHTS.get(category, 5.0)
    return float(tier_weights.get(category, default_score))

# Stage 3b: Competitor sitemap miner
MAX_SITEMAP_DOMAINS = 25
MAX_CHILD_SITEMAPS = 2
MAX_SITEMAP_KEYWORDS = 500
MAX_KEYWORDS_PER_DOMAIN = 25
SITEMAP_TIMEOUT_SEC = 8
SITEMAP_DELAY_SEC = 0.5
SITEMAP_SKIP_SUBDOMAIN_PREFIXES: tuple[str, ...] = (
    "help.",
    "support.",
    "docs.",
    "community.",
    "forum.",
    "forums.",
    "kb.",
    "status.",
    "blog.",
    "news.",
    "learn.",
    "apps.",
)
SITEMAP_SKIP_DOMAINS: set[str] = {
    "google.com",
    "youtube.com",
    "reddit.com",
    "github.com",
    "microsoft.com",
    "apple.com",
    "adobe.com",
    "canva.com",
    "paypal.com",
    "stripe.com",
    "wikipedia.org",
    "aws.amazon.com",
    "cloudflare.com",
    "kinsta.com",
    "w3schools.com",
    "fiverr.com",
    "upwork.com",
    "wise.com",
    "nytimes.com",
    "amazon.com",
    "homedepot.com",
    "irs.gov",
    "quora.com",
    "stackexchange.com",
    "medium.com",
    "facebook.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "linkedin.com",
    "tiktok.com",
    "oracle.com",
    "salesforce.com",
    "mozilla.org",
    "nerdwallet.com",
    "hrblock.com",
    "zoho.com",
}
SITEMAP_NON_TOOL_SLUGS: set[str] = {
    "about",
    "about-us",
    "contact",
    "contact-us",
    "privacy",
    "privacy-policy",
    "terms",
    "terms-of-service",
    "tos",
    "blog",
    "tag",
    "tags",
    "category",
    "categories",
    "author",
    "authors",
    "faq",
    "help",
    "support",
    "pricing",
    "login",
    "signin",
    "signup",
    "register",
    "careers",
    "jobs",
    "press",
    "legal",
    "cookie",
    "cookies",
    "sitemap",
    "feed",
    "index",
    "home",
    "hc",
    "articles",
    "article",
    "kb",
    "docs",
    "guide",
    "guides",
    "en-us",
    "en",
    "de",
    "fr",
    "es",
    "pt",
    "it",
    "nl",
    "ja",
    "ko",
    "zh",
    "ru",
    "pl",
    "tr",
}

# Stage 4: Deterministic ranking (45 competition + 45 percentile demand + 5 trend + 5 CPC value = 100 max)
TOP_BLUEPRINT_COUNT = 30
COMPETITION_MAX_POINTS = 45.0
DEMAND_MAX_POINTS = 45.0
VALUE_MAX_POINTS = 5.0
CPC_FULL_SCORE_USD = 5.0
TREND_POINTS: dict[str, float] = {
    "growing": 5.0,
    "stable": 2.5,
    "declining": 0.0,
    "unknown": 0.0,
}


def _is_usd_currency(currency: str | None) -> bool:
    clean = (currency or "").strip().upper()
    return clean in {"", "USD", "$", "US$"}


def compute_cpc_value_points(
    cpc: float | None,
    currency: str | None = "USD",
    fx_to_usd: float | None = None,
) -> float:
    """Return 0..VALUE_MAX_POINTS from real USD (or FX-converted) CPC, or 0.0 otherwise."""
    if cpc is None:
        return 0.0
    try:
        val = float(cpc)
    except (TypeError, ValueError):
        return 0.0
    if val != val or val <= 0:  # NaN or <= 0
        return 0.0
    if _is_usd_currency(currency):
        usd_val = val
    elif fx_to_usd is not None and fx_to_usd > 0:
        usd_val = val * float(fx_to_usd)
    else:
        return 0.0
    return round(min(VALUE_MAX_POINTS, (usd_val / CPC_FULL_SCORE_USD) * VALUE_MAX_POINTS), 2)


def classify_cpc_value_tier(
    cpc: float | None,
    currency: str | None = "USD",
    fx_to_usd: float | None = None,
) -> str:
    """Return CPC-derived value label with accurate currency or `'assumed'` when absent."""
    if cpc is None:
        return "assumed"
    try:
        val = float(cpc)
    except (TypeError, ValueError):
        return "assumed"
    if val != val or val < 0:
        return "assumed"
    curr = (currency or "").strip().upper()
    if _is_usd_currency(curr):
        if val >= 3.0:
            return f"CPC ${val:.2f} (High)"
        if val >= 1.0:
            return f"CPC ${val:.2f} (Medium)"
        return f"CPC ${val:.2f} (Low)"
    if fx_to_usd is not None and fx_to_usd > 0:
        usd_val = val * float(fx_to_usd)
        if usd_val >= 3.0:
            tier = "High"
        elif usd_val >= 1.0:
            tier = "Medium"
        else:
            tier = "Low"
        return f"CPC {val:.2f} {curr} (~${usd_val:.2f} USD, {tier})"
    return f"CPC {val:.2f} {curr} (unconverted)"


def resolve_locale(
    country: str | None = None,
    language: str | None = None,
) -> dict[str, str]:
    """Resolve country (`gl`) and language (`hl`) codes across Autocomplete, Trends, and Serper."""
    gl = (country if country is not None else DEFAULT_COUNTRY).strip().lower() or "us"
    hl_raw = (language if language is not None else DEFAULT_LANGUAGE).strip().lower() or "en"
    hl = hl_raw.split("-")[0]
    trends_geo = gl.upper()
    trends_hl = hl_raw if "-" in hl_raw else f"{hl}-{trends_geo}"
    return {
        "gl": gl,
        "hl": hl,
        "trends_geo": trends_geo,
        "trends_hl": trends_hl,
    }


def get_selected_industries(industry: str = "all") -> list[str]:
    """Return industry keys matching `--industry` (`all` or a specific key)."""
    if industry == "all":
        return list(INDUSTRY_CONFIGS.keys())
    if industry not in INDUSTRY_CONFIGS:
        raise ValueError(
            f"Unknown industry '{industry}'. Valid options: {', '.join(INDUSTRY_CONFIGS.keys())}"
        )
    return [industry]


def get_industry_benchmark(industry: str | None) -> str:
    """Return the Google Trends benchmark keyword for `industry`."""
    if industry and industry in INDUSTRY_CONFIGS:
        return str(INDUSTRY_CONFIGS[industry]["benchmark"])
    return DEFAULT_TRENDS_BENCHMARK


def get_industry_rpm_tier(industry: str | None) -> str:
    """Return the configured RPM assumption tier for `industry`."""
    if industry and industry in INDUSTRY_CONFIGS:
        return str(INDUSTRY_CONFIGS[industry].get("rpm_tier", "Low"))
    return "Low"


def _read_keys_from_file(path: Path, service_prefix: str) -> list[str]:
    """Read comma-separated API keys for `service_prefix` from an optional untracked keys file."""
    if not path.exists():
        return []
    keys: list[str] = []
    prefix_lower = service_prefix.strip().lower()
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        if lhs.strip().lower() in {prefix_lower, f"{prefix_lower}_api_key", f"{prefix_lower}_api_keys"}:
            for token in rhs.split(","):
                clean = token.strip().strip('"').strip("'")
                if clean and clean not in keys:
                    keys.append(clean)
    return keys


def get_gemini_api_keys(fallback_file: Path | None = None) -> list[str]:
    """Return ordered Gemini API keys from `.env` (`GEMINI_API_KEY`/`GEMINI_API_KEYS`) and `api keys.txt`."""
    keys: list[str] = []
    for env_name in ("GEMINI_API_KEYS", "GEMINI_API_KEY"):
        raw = os.getenv(env_name, "").strip()
        if not raw:
            continue
        for token in raw.split(","):
            clean = token.strip().strip('"').strip("'")
            if clean and clean not in keys:
                keys.append(clean)
    key_file = fallback_file if fallback_file is not None else API_KEYS_PATH
    for clean in _read_keys_from_file(key_file, "gemini"):
        if clean not in keys:
            keys.append(clean)
    return keys


def get_serper_api_key() -> str:
    """Return SERPER_API_KEY from the environment (with optional `api keys.txt` fallback)."""
    env_val = os.getenv("SERPER_API_KEY", "").strip()
    if env_val:
        return env_val
    file_keys = _read_keys_from_file(API_KEYS_PATH, "serper")
    return file_keys[0] if file_keys else ""


def get_gemini_api_key() -> str:
    """Return the primary Gemini API key (env first, then optional `api keys.txt`)."""
    keys = get_gemini_api_keys()
    return keys[0] if keys else ""
