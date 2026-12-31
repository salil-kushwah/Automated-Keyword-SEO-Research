# Automated SEO Micro-Tool Research Pipeline

A modular Python CLI pipeline that discovers, demand-filters, SERP-audits, ranks, and clusters low-competition, high-RPM micro-tool ideas using strictly free endpoints and local MD5 disk caching.

## Features

- **Stage 1 (`pipeline/step1_harvest.py`)**: Queries Google Autocomplete XML (`https://google.com/complete/search`) across 9 configured industries (`INDUSTRY_CONFIGS`), filters junk via `PRE_SERP_BLOCKLIST_PATTERNS`, optionally runs 2nd-hop `--deep` expansion, and writes `data/1_raw_keywords.json`.
- **Stage 2 (`pipeline/step2_trends.py`)**: Evaluates 5-year US interest and trend direction (`growing`, `stable`, `declining`) via `pytrends` per industry in batches of 4 + that industry's benchmark keyword (`2.0s` delay with exponential backoff on HTTP 429, cache-based resume, and masked-keyword rescue) to `data/2_trend_filtered.json`.
- **Stage 3 (`pipeline/step3_serp_audit.py`)**: Fetches top-10 US SERPs via `https://google.serper.dev/search` (capped at `MAX_SERP_CANDIDATES_PER_INDUSTRY = 25`), audits competition + strict tool intent via Gemini (`SerpAuditResult` `v4`, `4.0s` delay), writes `data/3_audited_opportunities.json`, and saves `BUILD` `relatedSearches` to `data/3b_wave2_related_keywords.json`.
- **Stage 3b (`pipeline/step3b_sitemap_miner.py`)**: Crawls indie competitor `sitemap.xml` / `robots.txt` from `BUILD` results (excluding `SITEMAP_SKIP_DOMAINS`, capped at `25` domains) and extracts tool-like slugs to `data/3c_sitemap_keywords.json`.
- **Stage 4 (`pipeline/step4_cluster_export.py`)**: Deterministically ranks opportunities in Pandas (`BUILD`, `LOW_DEMAND`, `UNKNOWN_DEMAND`, `SKIP`) to `output/winning_tools.csv` (`industry` column included) and clusters the top `30` `"BUILD"` candidates into cohesive single-domain hubs in `output/site_blueprint.md`.
- **MD5 Disk Caching (`utils/cache.py`)**: Persists every external response under `data/cache/<namespace>/<md5>.json` so re-runs and prompt iterations avoid wasting API credits.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Add your free keys to `.env`:

```env
SERPER_API_KEY=your_serper_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

## Usage

```powershell
# Preview per-industry queries, cache hits, and Serper credit estimates with zero external calls
python main.py --step all --industry all --dry-run

# Run individual stages (optionally scoped to one industry)
python main.py --step 1 --industry fintech_freelance --deep
python main.py --step 2 --industry fintech_freelance
python main.py --step 3 --industry fintech_freelance
python main.py --step 3b
python main.py --step 4

# Run the entire Wave 1 pipeline across all 9 industries
python main.py --step all --industry all

# Run Wave 2 (relatedSearches + sitemap leads deduplicated against Wave 1)
python main.py --wave2 --industry all
```

## Tests

```powershell
pytest -v
```

