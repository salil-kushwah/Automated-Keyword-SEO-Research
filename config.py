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

RAW_KEYWORDS_PATH = DATA_DIR / "1_raw_keywords.json"
TREND_FILTERED_PATH = DATA_DIR / "2_trend_filtered.json"
AUDITED_OPPORTUNITIES_PATH = DATA_DIR / "3_audited_opportunities.json"
WAVE2_RELATED_KEYWORDS_PATH = DATA_DIR / "3b_wave2_related_keywords.json"
SITEMAP_KEYWORDS_PATH = DATA_DIR / "3c_sitemap_keywords.json"
WAVE2_MERGED_KEYWORDS_PATH = DATA_DIR / "3d_wave2_merged_keywords.json"
WAVE2_TREND_FILTERED_PATH = DATA_DIR / "2_wave2_trend_filtered.json"
WAVE2_AUDITED_OPPORTUNITIES_PATH = DATA_DIR / "3_wave2_audited_opportunities.json"
WINNING_TOOLS_CSV_PATH = OUTPUT_DIR / "winning_tools.csv"
SITE_BLUEPRINT_MD_PATH = OUTPUT_DIR / "site_blueprint.md"

# Stage 1: Multi-industry discovery niches & per-industry Trends benchmarks
INDUSTRY_CONFIGS: dict[str, dict[str, Any]] = {
    "dev_ai": {
        "benchmark": "regex tester",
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
        "benchmark": "stripe fee calculator",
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
        "benchmark": "etsy fee calculator",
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
        "benchmark": "bpm to ms",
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

AUTOCOMPLETE_URL = "http://google.com/complete/search"
AUTOCOMPLETE_GL = "us"
AUTOCOMPLETE_HL = "en"
AUTOCOMPLETE_TIMEOUT_SEC = 10
AUTOCOMPLETE_DELAY_SEC = 0.5

# Stage 2: Google Trends demand & trend filtering
TRENDS_TIMEFRAME = "today 5-y"
TRENDS_GEO = "US"
TRENDS_HL = "en-US"
TRENDS_TZ = 360
TRENDS_BATCH_SIZE = 4
DEFAULT_TRENDS_BENCHMARK = "regex tester"
TRENDS_DELAY_SEC = 2.0
TRENDS_MAX_RETRIES = 4
TRENDS_BACKOFF_BASE_SEC = 4.0
# Keep real long-tail demand relative to each industry's mid-volume benchmark while dropping dead 0.0 queries.
MIN_AVG_INTEREST = 0.01
TRENDS_RESCUE_PASSES = 1
TRENDS_MASKED_SIBLING_PEAK = 75.0
TREND_SLOPE_GROWTH_THRESHOLD = 0.05
TREND_SLOPE_DECLINE_THRESHOLD = -0.05

# Stage 3: Serper.dev + Gemini SERP audit
SERPER_URL = "https://google.serper.dev/search"
SERPER_GL = "us"
SERPER_NUM_RESULTS = 5
SERPER_TIMEOUT_SEC = 15
MAX_SERP_CANDIDATES_PER_INDUSTRY = 25
# Use gemini-3.5-flash-lite (gemini-2.5-flash returns 404 NOT_FOUND for new API keys)
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS: list[str] = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
GEMINI_DELAY_SEC = 4.0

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

# Stage 4: Deterministic ranking & blueprint clustering
TOP_BLUEPRINT_COUNT = 30
SCORE_WEIGHT_WEAK_SERP = 0.75
SCORE_WEIGHT_DEMAND = 0.10
TREND_BONUSES: dict[str, float] = {
    "growing": 10.0,
    "stable": 4.0,
    "declining": -8.0,
}
RPM_BONUSES: dict[str, float] = {
    "High": 12.0,
    "Medium": 6.0,
    "Low": 0.0,
}
EXECUTION_BONUSES: dict[str, float] = {
    "Client-Side": 5.0,
    "Oracle-Backend": 0.0,
}
WIDGET_BLOCK_PENALTY = -35.0
SKIP_VERDICT_PENALTY = -40.0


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


def get_serper_api_key() -> str:
    """Return SERPER_API_KEY from the environment."""
    return os.getenv("SERPER_API_KEY", "").strip()


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from the environment."""
    return os.getenv("GEMINI_API_KEY", "").strip()
