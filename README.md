# Automated SEO Micro-Tool Research Pipeline

A modular Python CLI pipeline that discovers, demand-filters, SERP-audits, ranks, and clusters low-competition, high-RPM micro-tool ideas using strictly free endpoints and local MD5 disk caching.

## Features

- **Stage 1 (`pipeline/step1_harvest.py`)**: Queries Google Autocomplete XML (`http://google.com/complete/search`) across seed niches and intent modifiers (`0.5s` delay), deduplicating results to `data/1_raw_keywords.json`.
- **Stage 2 (`pipeline/step2_trends.py`)**: Evaluates 5-year US interest and trend direction (`growing`, `stable`, `declining`) via `pytrends` in batches of 4 + 1 fixed benchmark keyword (`"regex tester"`) for cross-batch normalization (`2.0s` delay with exponential backoff on HTTP 429, cache-based resume, and a masked-keyword rescue pass) to `data/2_trend_filtered.json`.
- **Stage 3 (`pipeline/step3_serp_audit.py`)**: Fetches top-5 US SERPs via `https://google.serper.dev/search` (capped by `MAX_SERP_CANDIDATES` in `config.py`, currently `165`) and audits competition weaknesses + strict tool intent via Gemini structured JSON (`SerpAuditResult` `v2`, `4.0s` rate-limit delay) to `data/3_audited_opportunities.json`.
- **Stage 4 (`pipeline/step4_cluster_export.py`)**: Deterministically ranks opportunities in Pandas to `output/winning_tools.csv` and groups top `"BUILD"` candidates into cohesive niche site hubs in `output/site_blueprint.md`.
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
# Preview queries, cache hits, and API requirements with zero external calls
python main.py --step all --dry-run

# Run individual stages
python main.py --step 1
python main.py --step 2
python main.py --step 3
python main.py --step 4

# Or run the entire pipeline
python main.py --step all
```

## Tests

```powershell
pytest -v
```

