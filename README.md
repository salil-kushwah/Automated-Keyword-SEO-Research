# Automated SEO Micro-Tool Research Pipeline

A modular Python CLI pipeline that discovers, demand-filters, SERP-audits, ranks, and clusters micro-tool keyword opportunities. `BUILD` verdicts require measured search data rather than AI guesses, every exported number declares its data source and confidence, and missing data stays explicitly unknown.

## Pipeline Stages & Data Sources

| Stage | Module | Data Source | Output / Purpose |
|---|---|---|---|
| **GKP Import** (`--step gkp`) | `utils/keyword_planner.py` | Google Keyword Planner CSV/TSV (`--gkp-csv`) | Measured monthly search volume & CPC (`data/gkp_keywords.json`) |
| **Stage 1** (`--step 1`) | `pipeline/step1_harvest.py` | Google Autocomplete XML (`gl`/`hl`) | Candidate tool keywords (`data/1_raw_keywords.json`), reports `empty_seeds` |
| **Stage 2** (`--step 2`) | `pipeline/step2_trends.py` | Google Trends via `PytrendsProvider` or offline `CsvTrendsProvider` (`--trends-csv`) | Anchor-scaled demand + 52w trend slope (`data/2_trend_filtered.json`) |
| **Stage 3** (`--step 3`) | `pipeline/step3_serp_audit.py` | Serper.dev (`num=10`, `gl`/`hl`) + Gemini (`v6` structured JSON) | Mixed-demand candidate selection, Python competition scores & SERP flags (`data/3_audited_opportunities.json`, `data/3b_wave2_related_keywords.json`) |
| **Stage 3b** (`--step 3b`) | `pipeline/step3b_sitemap_miner.py` | Indie competitor `robots.txt` / `sitemap.xml` | Fair per-industry domain sharing (max `25` domains) -> `data/3c_sitemap_keywords.json` |
| **Stage 4** (`--step 4`) | `pipeline/step4_cluster_export.py` | Aggregated JSON + GKP metrics + Gemini blueprint | Deduplicated ranked CSV (`output/winning_tools.csv`) + site blueprint (`output/site_blueprint.md`) |

All persisted stage artifacts carry `schema_version = 2` so legacy rows are excluded rather than mixed on reruns. Disk caches under `data/cache/<namespace>/` enforce per-source TTLs (`trends`: `14` days; `autocomplete`, `gemini`, `sitemaps`, and `blueprint`: `30` days; `serper`: no expiry), and Serper cache keys include query, `gl`, `hl`, and `num` while still reusing existing `5`-result caches when `10`-result entries miss.

## Scoring Breakdown (`0–100`)

`output/winning_tools.csv` exports itemized points (`comp_points + demand_points + trend_points + value_points = composite_score`) alongside explicit source columns (`comp_source`, `demand_source`, `trend_source`, `value_source`), `confidence`, merged near-duplicate `variants`, and a one-line `reason`:

1. **Competition (`comp_points`, max `45.0`)**  
   Computed deterministically in Python from top-10 Serper organic results classified by Gemini (`forum`, `article`, `other`, `app_store`, `small_site_tool`, `official_page`, `big_site_tool`), weighted by rank (`max(1, 6 - pos)`) and 3 domain strength tiers (`authority`, `major_platform`, `indie`) via `get_category_weakness_score`. Strong domains (`.gov`/`.edu`/major publishers & tools) lower weakness scores across **every** result type, including articles and forums. Keywords below `MIN_BUILD_COMPETITION_SCORE = 3.5` are skipped.
2. **Demand (`demand_points`, max `45.0`)**  
   Percentile-ranked within each cohort (`BUILD` keywords use Google Keyword Planner `monthly_searches`; `CANDIDATE` keywords without GKP use anchor-scaled `cross_industry_interest`). Keywords whose Trends benchmark averages below `TRENDS_MIN_RELIABLE_BENCHMARK_AVG = 10.0` (after solo and bridge-term retries) become `UNKNOWN_DEMAND` with `0.0` demand points.
3. **52-Week Trend (`trend_points`, max `5.0`)**  
   Recent 52 complete weeks vs prior 52 weeks (`±20%` threshold): `growing = 5.0`, `stable = 2.5`, `declining = 0.0`, `unknown = 0.0`.
4. **Monetization Value (`value_points`, max `5.0`)**  
   Linear from measured GKP CPC (`min(5.0, (cpc / 5.0) * 5.0)`). When CPC is absent, `value_source = "assumed"`, `estimated_rpm_tier = "assumed"`, and `value_points = 0.0`.

## Deterministic Verdicts & Confidence

Gemini only classifies SERP result types, query intent, and widgets (`SerpAIClassification`). Python (`compute_verdict_from_signals` and Step 4 guards) assigns the final verdict:

- **`BUILD`**: Passes all SERP/filter/competition checks **and** has measured GKP `monthly_searches >= 100`.
- **`CANDIDATE`**: Passes SERP/filter/Trends checks but has no GKP volume yet (cannot become `BUILD` until GKP confirms demand).
- **`LOW_DEMAND`**: Measured GKP `< 100` searches/mo or anchor-scaled Trends `< 5.0`.
- **`UNKNOWN_DEMAND`**: Missing/unreliable demand signal (no GKP volume and Trends failed benchmark reliability or returned empty).
- **`SKIP`**: Stale year (allows prior year `current_year - 1` for tax queries; ignores numbers before measurement units like `2000 watt`), non-tool intent, Google widget/one-line fact answer, competition score `< 3.5`, or brand dominance (`>= 3` of top 5 results sharing one registrable root domain).

### Review Flags & Confidence

- **Consistency check**: Keywords sharing `>= 4` of their top 5 URLs with different verdicts keep separate rows, both receive `needs_review = True`, and both explain the conflict in `review_reason`.
- **Exact-match domain (EMD) check**: Queries whose core words match a top-5 root domain stem are flagged `needs_review = True` for manual brand verification without auto-skipping.
- **Confidence**:
  - `high`: Measured exact GKP monthly searches (`google_keyword_planner`), measured GKP CPC, SERP classifications (`gemini_serp_classification_and_domain_rules`), known 52w trend slope, and no review flags.
  - `medium`: Partial or indirect data (Trends-only `CANDIDATE`, bucketed GKP range `gkp_range`, `assumed` CPC, unknown 52w trend, or legacy SERP score) with no review flags.
  - `low`: Flagged `needs_review = True`, `UNKNOWN_DEMAND`, missing demand/SERP source, or fewer than 3 classified organic results.

## Known Limits

- **`pytrends` is archived upstream**: Google Trends changes or HTTP 429 limits can break live Step 2 requests. The pipeline raises an actionable `TrendsProviderError` suggesting `--trends-csv <path>` (`CsvTrendsProvider`) as an offline backup for exported Google Trends `multiTimeline.csv` or `keyword,avg_interest` files.
- **AI Overview detection via Serper**: Standard Serper payloads often omit Google AI Overviews; when absent from the JSON schema, `has_ai_overview` is recorded honestly as `"unknown"` rather than `"no"`. Step 3 also warns if an entire run detects `0` `answerBox` entries.
- **Keyword Planner ranges**: Google Ads accounts without active ad spend export volume buckets (e.g. `1K–10K`), which are imported using range midpoints (`demand_source = "gkp_range"`) and capped at `"medium"` confidence.
- **LLM SERP classification**: Although scoring weights and verdicts are deterministic in Python, per-result category tags, intent flags, and fallback Gemini model selections still reflect model judgment (`model_used` records whichever primary or fallback model actually responded).
- **Schema & partial resume upgrades**: Pre-`schema_version = 2` records in `data/` are excluded during reruns (`Step 4` stops without writing output if no compatible rows exist). Cached `5`-result Serper responses are reused without expiry, and hitting Gemini's daily quota (`RPD`) saves completed Step 3/Step 4 progress and stops cleanly so the run can be resumed later.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Add your keys to `.env`:

```env
SERPER_API_KEY=your_serper_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

## Usage

```powershell
# Preview queries, cache coverage, and estimated Serper credits (0 external calls)
python main.py --step all --industry all --dry-run

# Import measured monthly searches & CPC from Google Keyword Planner
python main.py --step gkp --gkp-csv path\to\keyword_planner.csv

# Configure target country / language (defaults: us / en)
python main.py --step all --country ca --language fr --dry-run

# Run Stage 2 using an exported Google Trends CSV backup if pytrends fails
python main.py --step 2 --industry infra_dns --trends-csv path\to\multiTimeline.csv

# Run individual stages or full pipeline
python main.py --step 1 --industry fintech_freelance --deep
python main.py --step 2 --industry fintech_freelance
python main.py --step 3 --industry fintech_freelance
python main.py --step 3b
python main.py --step 4
python main.py --step all --industry all --gkp-csv path\to\keyword_planner.csv

# Run Wave 2 (relatedSearches + sitemap leads deduplicated against Wave 1)
python main.py --wave2 --industry all
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
