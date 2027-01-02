"""Central configuration: paths, seeds, API settings, and every scoring assumption."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "output"

# Persisted rows with another version are ignored instead of mixed in.
DATA_SCHEMA_VERSION = 2

# Max cache age in days per namespace (`None` = never expires).
CACHE_MAX_AGE_DAYS: dict[str, int | None] = {
    "autocomplete": 30,
    "trends": 30,
    "serper": None,  # paid credits: never refetch automatically
    "gemini": None,  # keyed by SERP content, so it cannot go stale
    "triage": None,
    "sitemaps": 30,
    "fx": 7,
}

DEFAULT_COUNTRY = os.getenv("SEO_COUNTRY", "us").strip().lower() or "us"
DEFAULT_LANGUAGE = os.getenv("SEO_LANGUAGE", "en").strip().lower() or "en"


def get_cache_max_age_days(namespace: str) -> float | None:
    """Return the configured max cache age for `namespace` (None = no expiry)."""
    return CACHE_MAX_AGE_DAYS.get(namespace.strip().strip("/\\"))


@dataclass(frozen=True)
class Workspace:
    """File locations for one country/language, so markets never overwrite each other."""

    gl: str
    hl: str
    data_dir: Path
    output_dir: Path

    @property
    def raw_keywords(self) -> Path:
        return self.data_dir / "1_raw_keywords.json"

    @property
    def sitemap_keywords(self) -> Path:
        return self.data_dir / "3c_sitemap_keywords.json"

    @property
    def audited(self) -> Path:
        return self.data_dir / "3_audited_opportunities.json"

    @property
    def gkp(self) -> Path:
        return self.data_dir / "gkp_keywords.json"

    @property
    def trends(self) -> Path:
        return self.data_dir / "trends.json"

    @property
    def gsc(self) -> Path:
        return self.data_dir / "gsc_queries.json"

    @property
    def gkp_batches(self) -> Path:
        return self.output_dir / "gkp_batches"

    @property
    def csv(self) -> Path:
        return self.output_dir / "winning_tools.csv"

    @property
    def report(self) -> Path:
        return self.output_dir / "site_blueprint.md"


def get_workspace(country: str | None = None, language: str | None = None) -> Workspace:
    """Resolve locale paths. us/en keeps the original top-level folders."""
    gl = (country or DEFAULT_COUNTRY).strip().lower() or "us"
    hl = (language or DEFAULT_LANGUAGE).strip().lower().split("-")[0] or "en"
    if not re.fullmatch(r"[a-z]{2}", gl):
        raise ValueError(f"'{gl}' is not a two-letter country code. Use us, gb, ca, in, and so on.")
    if not re.fullmatch(r"[a-z]{2,3}", hl):
        raise ValueError(f"'{hl}' is not a language code. Use en, fr, de, and so on.")
    if (gl, hl) == ("us", "en"):
        return Workspace(gl, hl, DATA_DIR, OUTPUT_DIR)
    return Workspace(gl, hl, DATA_DIR / f"{gl}-{hl}", OUTPUT_DIR / f"{gl}-{hl}")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

# `modifiers` (optional) replaces INTENT_MODIFIERS for a topic.
# `rpm_usd` = (low, likely, high) display-ad revenue per 1,000 pageviews.
# These are ASSUMPTIONS, not measurements: replace them with your own ad data.
INDUSTRY_CONFIGS: dict[str, dict[str, Any]] = {
    "dev_ai": {
        "rpm_usd": (1.0, 3.0, 7.0),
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
        "rpm_usd": (2.0, 5.0, 12.0),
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
        "rpm_usd": (4.0, 10.0, 25.0),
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
        "rpm_usd": (3.0, 7.0, 16.0),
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
        "rpm_usd": (5.0, 13.0, 30.0),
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
        "rpm_usd": (3.0, 7.0, 16.0),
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
        "rpm_usd": (3.0, 8.0, 18.0),
        "seeds": [
            "concrete yard",
            "tile grout",
            "btu room",
            "solar panel sizing",
            "battery amp hour",
            "wire gauge",
            "paint coverage",
            "board foot",
            "roof pitch",
            "stair stringer",
            "fence",
            "gravel",
            "mulch",
            "drywall",
            "rebar",
            "deck",
            "brick",
            "flooring",
        ],
    },
    "design_3dprint": {
        "rpm_usd": (1.5, 4.0, 9.0),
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
        "rpm_usd": (1.0, 3.0, 7.0),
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
    "gaming_hardware": {
        "rpm_usd": (1.0, 2.5, 6.0),
        "seeds": [
            "click speed",
            "mouse dpi",
            "mouse sensitivity",
            "reaction time",
            "keyboard test",
            "controller test",
            "monitor refresh rate",
            "fps",
            "webcam test",
            "dead pixel",
            "speaker test",
            "gamepad test",
            "touch screen test",
            "keyboard ghosting",
            "headphone test",
            "screen resolution",
            "spacebar",
            "typing speed",
        ],
    },
    "text_writing": {
        "rpm_usd": (1.5, 4.0, 9.0),
        "seeds": [
            "word",
            "character",
            "case",
            "readability",
            "duplicate line",
            "reading time",
            "essay length",
            "fancy text",
            "syllable",
            "text to handwriting",
        ],
        "modifiers": [
            "counter",
            "checker",
            "converter",
            "remover",
            "calculator",
            "generator",
            "online free",
        ],
    },
    "education": {
        "rpm_usd": (2.0, 5.0, 11.0),
        "seeds": [
            "gpa",
            "final grade",
            "weighted grade",
            "test grade",
            "citation",
            "ap score",
            "sat score",
            "class average",
            "credit hours",
            "study schedule",
        ],
        "modifiers": [
            "calculator",
            "generator",
            "converter",
            "maker",
            "checker",
            "online free",
        ],
    },
    "dates_time": {
        "rpm_usd": (1.5, 4.0, 9.0),
        "seeds": [
            "age",
            "days between dates",
            "work hours",
            "time card",
            "time zone",
            "week number",
            "military time",
            "countdown",
            "time duration",
            "pay period",
        ],
        "modifiers": [
            "calculator",
            "converter",
            "generator",
            "counter",
            "chart",
            "online free",
        ],
    },
    "random_fun": {
        "rpm_usd": (1.0, 2.5, 6.0),
        "seeds": [
            "wheel",
            "random name",
            "dice",
            "team",
            "random number",
            "bingo card",
            "username",
            "secret santa",
            "bracket",
            "yes or no",
        ],
        "modifiers": [
            "spinner",
            "generator",
            "picker",
            "roller",
            "maker",
            "online free",
        ],
    },
    "word_games": {
        "rpm_usd": (1.0, 3.0, 7.0),
        "seeds": [
            "word unscrambler",
            "anagram",
            "crossword",
            "sudoku",
            "word search",
            "wordle",
            "cryptogram",
            "rhyme",
            "scrabble word",
            "nonogram",
        ],
        "modifiers": [
            "solver",
            "helper",
            "finder",
            "maker",
            "generator",
            "online free",
        ],
    },
    "game_helpers": {
        "rpm_usd": (1.0, 2.5, 6.0),
        "seeds": [
            "minecraft circle",
            "minecraft enchantment",
            "roblox tax",
            "pokemon type",
            "dnd encounter",
            "osrs",
            "elden ring build",
            "stardew valley",
            "pokemon iv",
            "cs2 trade up",
        ],
        "modifiers": [
            "calculator",
            "generator",
            "planner",
            "maker",
            "simulator",
            "online free",
        ],
    },
    "automotive": {
        "rpm_usd": (3.0, 8.0, 18.0),
        "seeds": [
            "tire size",
            "gear ratio",
            "fuel cost",
            "0 60",
            "wheel offset",
            "horsepower",
            "engine displacement",
            "towing capacity",
            "bike gear",
            "car depreciation",
        ],
        "modifiers": [
            "calculator",
            "comparison",
            "converter",
            "chart",
            "checker",
            "online free",
        ],
    },
    "crafts_kitchen": {
        "rpm_usd": (3.0, 7.0, 16.0),
        "seeds": [
            "yarn",
            "quilt",
            "knitting gauge",
            "cross stitch",
            "sourdough",
            "recipe",
            "baking pan",
            "soap",
            "candle wax",
            "fabric yardage",
        ],
        "modifiers": [
            "calculator",
            "converter",
            "generator",
            "maker",
            "chart",
            "online free",
        ],
    },
    "image_pdf": {
        "rpm_usd": (1.0, 3.0, 7.0),
        "seeds": [
            "image resizer",
            "heic to jpg",
            "image compressor",
            "merge pdf",
            "favicon",
            "pixel art",
            "image to ascii",
            "passport photo",
            "color palette",
            "exif",
        ],
        "modifiers": [
            "converter",
            "generator",
            "viewer",
            "maker",
            "remover",
            "online free",
        ],
    },
    "science_stats": {
        "rpm_usd": (1.5, 4.0, 9.0),
        "seeds": [
            "standard deviation",
            "sample size",
            "molarity",
            "dilution",
            "z score",
            "matrix",
            "triangle",
            "half life",
            "punnett square",
            "significant figures",
        ],
        "modifiers": [
            "calculator",
            "solver",
            "generator",
            "converter",
            "counter",
            "online free",
        ],
    },
}

# Topics keyword triage may assign besides the industries above.
EXTRA_TOPIC_RPM_USD: dict[str, tuple[float, float, float]] = {
    "health": (3.0, 8.0, 18.0),
    "general": (2.0, 5.0, 12.0),
}

# Plain-language meaning of each topic, shown to Gemini during triage.
TOPIC_DESCRIPTIONS: dict[str, str] = {
    "dev_ai": "programming and data tools: JSON, YAML, SQL, JWT, base64, regex, cron, diff, LLM tokens",
    "infra_dns": "domains, DNS, email authentication, SSL, redirects, servers, networks",
    "fintech_freelance": "payment processor fees, freelancing, invoices, taxes, time tracking",
    "ecommerce_shipping": "online selling fees and profit, parcels, freight, boxes, SKUs",
    "realestate_finance": "property, mortgages, loans, interest rates, business finance ratios",
    "marketing_seo": "SEO, meta tags, schema markup, UTM links, ads, A/B tests",
    "trades_diy": "building, wood, wiring, heating, solar, batteries, paint, farming, home projects",
    "design_3dprint": "CSS units, pixels, colours, contrast, images, print sizes, 3D printing",
    "audio_video": "music production, audio, video, subtitles, podcasts",
    "gaming_hardware": "games, mouse, keyboard, controller, monitor, click and reaction tests",
    "text_writing": "writing and plain text: word counts, letter case, readability, grammar, fancy fonts",
    "education": "school and study: grades, GPA, citations, flashcards, class tools",
    "dates_time": "dates, ages, time zones, work hours, countdowns",
    "random_fun": "random pickers, name and idea generators, party and decision tools",
    "word_games": "word games and puzzles: unscramblers, solvers, crosswords, sudoku",
    "game_helpers": "calculators and planners for specific video games or tabletop games",
    "automotive": "cars, motorcycles and bicycles: tires, gears, fuel, engines, towing",
    "crafts_kitchen": "sewing, knitting, crochet, cooking, baking, soap and candle making",
    "image_pdf": "editing and converting image and PDF files",
    "science_stats": "mathematics, statistics, physics, chemistry and biology",
    "health": "bodies, medicine, pets' health, fitness",
    "general": "none of the above",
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

# Always junk.
HARD_BLOCKLIST: list[str] = [
    "reddit",
    "login",
    "sign in",
    "not working",
    "not uploading",
    "what is",
    "meaning",
    "tutorial",
    "reviews",
    "jobs",
    "download app",
    "apk",
    "crack",
]
# Junk unless the keyword also names a tool ("pricing calculator" is fine).
SOFT_BLOCKLIST: list[str] = [
    "review",
    "pricing",
    "error",
    "fix",
    "definition",
    "course",
    "salary",
]

AUTOCOMPLETE_URL = "https://google.com/complete/search"
AUTOCOMPLETE_TIMEOUT_SEC = 10
AUTOCOMPLETE_DELAY_SEC = 0.5
AUTOCOMPLETE_MAX_CONSECUTIVE_FAILURES = 5

# ---------------------------------------------------------------------------
# Volume (Google Keyword Planner)
# ---------------------------------------------------------------------------

GKP_BATCH_SIZE = 1000
GKP_MAX_WORDS = 10
GKP_MAX_CHARS = 80
MIN_MONTHLY_SEARCHES = 100

# ---------------------------------------------------------------------------
# SERP audit
# ---------------------------------------------------------------------------

SERPER_URL = "https://google.serper.dev/search"
SERPER_NUM_RESULTS = 10
SERPER_TIMEOUT_SEC = 15
SERPER_MAX_RETRIES = 3
# Searches this big belong to giant sites, so they are audited last. (100k-1M stays in: 2 of the first 8 passed.)
HEAD_TERM_MIN_SEARCHES = 1_000_000
HEAD_TERM_FACTOR = 0.001
AUDIT_MAX_TOPIC_SHARE = 0.2  # no topic may use more of one run's credits, unless nothing else is left
AUDIT_ODDS_PRIOR = 8  # past results needed before a topic's own pass rate outweighs the average
# Labels Gemini got wrong, corrected after reading the real results page.
KEYWORD_CORRECTIONS: dict[str, dict[str, object]] = {
    "map calculator": {"is_medical": True},  # mean arterial pressure
    "live camera to camera": {"is_tool_query": False},  # video chat with strangers
    "deck checker": {"topic": "game_helpers"},  # card game decks, not building work
    "web cam to cam": {"is_tool_query": False},  # video chat with strangers
    "case checker": {"is_tool_query": False},  # US immigration case status
    "cutting calculator": {"is_medical": True},  # calories for losing weight
    "rpg builder": {"is_tool_query": False},  # game engines to install
    "builder planner": {"is_tool_query": False},  # paper planners
    "fence generator": {"is_tool_query": False},  # electric fence hardware
    "z score calculator": {"is_medical": False},  # statistics
    "z score generator": {"is_medical": False},
    "z score solver": {"is_medical": False},
    "dilution calculator": {"is_medical": False},  # lab chemistry
    "invoice due date calculator": {"is_medical": False},  # "due date" reads as pregnancy
}
AUDIT_NATIVE_FACTOR = 0.01  # Google shows its own tool, so audit these last too
DEFAULT_SERP_BUDGET = 100  # max NEW keywords (= paid Serper credits) per run
SERP_DOMINANT_ROOT_THRESHOLD = 3
AUDIT_MAX_CONSECUTIVE_FAILURES = 3
TRIAGE_BATCH_SIZE = 60

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS: list[str] = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
GEMINI_DELAY_SEC = 4.0

# ---------------------------------------------------------------------------
# Difficulty (0 = open field, 100 = locked up)
# ---------------------------------------------------------------------------

TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
TRANCO_MAX_AGE_DAYS = 30
UNLISTED_DOMAIN_STRENGTH = 8.0
WEAK_SITE_MIN_RANK = 200_000  # worse than this (or unlisted) = a site you can compete with
POSITION_WEIGHTS: tuple[float, ...] = (0.28, 0.15, 0.11, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02)
# How well each page type satisfies someone looking for a tool.
CATEGORY_FIT: dict[str, float] = {
    "big_site_tool": 1.0,
    "small_site_tool": 1.0,
    "official_page": 0.85,
    "article": 0.6,
    "app_store": 0.5,
    "other": 0.4,
    "forum": 0.35,
}
# Pages here can have a tool in the title without being one (videos, code, software reviews).
NEVER_TOOL_DOMAINS: frozenset[str] = frozenset(
    {"youtube.com", "github.com", "facebook.com", "reddit.com", "medium.com", "capterra.com", "softwareadvice.com", "g2.com"}
)
AUTHORITY_WEIGHT = 0.75
SATURATION_WEIGHT = 0.25
MAX_BUILD_DIFFICULTY = 55.0

# Free hosting: each subdomain is its own small site, not part of the host's authority.
SHARED_HOSTING_SUFFIXES: tuple[str, ...] = (
    "github.io",
    "gitlab.io",
    "vercel.app",
    "netlify.app",
    "pages.dev",
    "workers.dev",
    "web.app",
    "firebaseapp.com",
    "herokuapp.com",
    "onrender.com",
    "surge.sh",
    "blogspot.com",
    "wordpress.com",
    "wixsite.com",
    "weebly.com",
    "streamlit.app",
    "replit.app",
)

# ---------------------------------------------------------------------------
# Revenue estimate (all assumptions)
# ---------------------------------------------------------------------------

# (difficulty, likely share of searches that click your page once it has settled).
CLICK_SHARE_CURVE: tuple[tuple[float, float], ...] = (
    (0.0, 0.15),
    (25.0, 0.10),
    (40.0, 0.05),
    (55.0, 0.025),
    (70.0, 0.008),
    (100.0, 0.001),
)
CLICK_SHARE_LOW_FACTOR = 0.25
CLICK_SHARE_HIGH_FACTOR = 2.5
CLICK_SHARE_MAX = 0.30
GOOGLE_NATIVE_TOOL_FACTOR = 0.3
GOOGLE_WIDGET_RISK_FACTOR = 0.6
TREND_FACTORS: dict[str, float] = {
    "growing": 1.15,
    "stable": 1.0,
    "unknown": 1.0,
    "maybe growing": 1.05,
    "maybe declining": 0.9,
    "conflicting": 0.9,
    "declining": 0.7,
}
# (minimum CPC in USD, RPM multiplier), highest first.
CPC_RPM_FACTORS: tuple[tuple[float, float], ...] = ((10.0, 1.35), (3.0, 1.2), (0.5, 1.0), (0.0, 0.8))
SCORE_100_REVENUE_USD = 50.0  # likely monthly revenue that earns a score of 100

# Searches Google answers with its own built-in tool.
GOOGLE_NATIVE_TOOL_PATTERNS: tuple[str, ...] = (
    r"^(?:online |free |simple |basic )?calculator(?: online| free)?$",
    r"^(?:simple |free )?mortgage calculator$",
    r"^(?:show|use|us|my|open|big|smart|good|website|calculate) (?:me a )?calculator$",  # wants any calculator
    r"^(?:google|standard|normal|regular|math|calc|basic|scientific|conversion) (?:calculator|math|free)(?: app)?$",
    r"^(?:percentage|percent|tip|scientific) calculator$",
    r"^(?:online )?(?:timer|stopwatch|metronome|color picker|colour picker|speed test|internet speed test)$",
    r"^(?:coin flip|flip a coin|dice roller|roll a dice?|random number generator|spinner|bubble level|guitar tuner)$",
    r"^(?:{langs}) to (?:{langs})(?: translator| translation)?$".format(
        langs="english|spanish|french|german|dutch|russian|japanese|korean|italian|polish|portuguese|chinese|"
        "mandarin|arabic|hindi|turkish|ukrainian|swedish|greek|latin|vietnamese|thai|indonesian"
    ),
    r"^(?:currency|unit|temperature|length|weight) converter$",
    r"^(?:inches|inch|cm|mm|feet|ft|meters?|metres?|miles|km|yards|kg|lbs?|pounds|ounces|oz|grams?|liters?|litres?|"
    r"gallons|ml|cups|celsius|fahrenheit|mph|kph|acres|hectares|mb|gb|tb|kb)"
    r" to (?:inches|inch|cm|mm|feet|ft|meters?|metres?|miles|km|yards|kg|lbs?|pounds|ounces|oz|grams?|liters?|litres?|"
    r"gallons|ml|cups|celsius|fahrenheit|mph|kph|acres|hectares|mb|gb|tb|kb)(?: converter| calculator)?$",
)

# ---------------------------------------------------------------------------
# Trends (direction and seasonality only)
# ---------------------------------------------------------------------------

TRENDS_TIMEFRAME = "today 5-y"
TRENDS_TZ = 360
TRENDS_DELAY_SEC = 3.0
TRENDS_MAX_RETRIES = 2
TRENDS_BACKOFF_BASE_SEC = 15.0
TRENDS_MAX_PER_RUN = 40
TREND_MIN_NONZERO_WEEKS = 26
TREND_CHANGE_THRESHOLD = 0.20

# ---------------------------------------------------------------------------
# Search Console feedback
# ---------------------------------------------------------------------------

GSC_MIN_IMPRESSIONS = 50
GSC_MIN_KEYWORDS_FOR_CALIBRATION = 10
GSC_CALIBRATION_BOUNDS = (0.25, 4.0)

FALLBACK_FX_TO_USD: dict[str, float] = {"INR": 0.0107, "EUR": 1.1, "GBP": 1.3, "CAD": 0.72, "AUD": 0.66}
FX_URL = "https://api.frankfurter.dev/v1/latest"

# ---------------------------------------------------------------------------
# Sitemap mining
# ---------------------------------------------------------------------------

MAX_SITEMAP_DOMAINS = 25
MAX_CHILD_SITEMAPS = 3
SITEMAP_MAX_ATTEMPTS = 3  # runs to try a site that does not answer before giving up on it
MAX_SITEMAP_KEYWORDS = 1000
MAX_KEYWORDS_PER_DOMAIN = 60
SITEMAP_TIMEOUT_SEC = 8
SITEMAP_DELAY_SEC = 0.5
SITEMAP_MIN_DOMAIN_RANK = 10_000  # skip bigger sites: their sitemaps are mostly off-topic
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


def get_selected_industries(industry: str = "all") -> list[str]:
    """Return industry keys matching `--industry`."""
    if industry == "all":
        return list(INDUSTRY_CONFIGS)
    if industry not in INDUSTRY_CONFIGS:
        raise ValueError(f"Unknown industry '{industry}'. Valid options: {', '.join(INDUSTRY_CONFIGS)}")
    return [industry]


def get_topic_rpm(topic: str | None) -> tuple[float, float, float]:
    """Return the assumed (low, likely, high) page RPM in USD for a topic."""
    if topic in INDUSTRY_CONFIGS:
        return INDUSTRY_CONFIGS[topic]["rpm_usd"]
    return EXTRA_TOPIC_RPM_USD.get(topic or "", EXTRA_TOPIC_RPM_USD["general"])


def get_serper_api_key() -> str:
    """Return SERPER_API_KEY from the environment."""
    return os.getenv("SERPER_API_KEY", "").strip()


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from the environment."""
    return os.getenv("GEMINI_API_KEY", "").strip()
