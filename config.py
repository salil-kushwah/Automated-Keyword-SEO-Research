"""Central configuration for the 100% free SEO micro-tool research pipeline."""

from __future__ import annotations

import os
from pathlib import Path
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
WINNING_TOOLS_CSV_PATH = OUTPUT_DIR / "winning_tools.csv"
SITE_BLUEPRINT_MD_PATH = OUTPUT_DIR / "site_blueprint.md"

# Stage 1: Google Autocomplete harvesting
SEED_NICHES: list[str] = [
    "heic",
    "webp",
    "avif",
    "compress jpg to",
    "dmarc",
    "spf record",
    "http redirect",
    "ssl expiry",
    "stripe fee",
    "paypal fee",
    "upwork fee",
    "saas churn",
    "jwt",
    "cron expression",
    "llm token",
    "yaml to json",
]

INTENT_MODIFIERS: list[str] = [
    "converter",
    "calculator",
    "checker",
    "generator",
    "without upload",
    "bulk",
    "online free",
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
TRENDS_BENCHMARK_KEYWORD = "regex tester"
TRENDS_DELAY_SEC = 2.0
TRENDS_MAX_RETRIES = 4
TRENDS_BACKOFF_BASE_SEC = 4.0
# When benchmarked against "regex tester" (avg ~51), 0.01 keeps real long-tail demand while dropping dead 0.0 queries.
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
MAX_SERP_CANDIDATES = 165
# Use gemini-3.5-flash-lite (gemini-2.5-flash returns 404 NOT_FOUND for new API keys)
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_DELAY_SEC = 4.0

# Stage 4: Deterministic ranking & blueprint clustering
TOP_BLUEPRINT_COUNT = 20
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


def get_serper_api_key() -> str:
    """Return SERPER_API_KEY from the environment."""
    return os.getenv("SERPER_API_KEY", "").strip()


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from the environment."""
    return os.getenv("GEMINI_API_KEY", "").strip()

