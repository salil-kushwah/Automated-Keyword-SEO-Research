# SEO Micro-Tool Research

Finds ideas for small browser tools (calculators, converters, testers) that people search for, that a new site could rank for, and that could earn ad revenue.

Everything runs on free data. The one manual job is pasting keyword lists into Google Keyword Planner.

## How it works

| Step | What it does | Source |
|---|---|---|
| `harvest` | Finds keyword ideas from seed topics | Google Autocomplete |
| `volume` | Writes paste-ready lists of keywords that still need search volume | Google Keyword Planner (manual) |
| `audit` | Fetches page one for keywords with proven volume and labels each result | Serper + Gemini |
| `sitemaps` | Finds tools that small competitors built | Public sitemaps |
| `trends` | Checks direction and seasonality of BUILD keywords | Google Trends |
| `rank` | Scores everything and writes the build plan | Local |

A full run (`python main.py`) does `volume` last, so the lists include everything the other steps just found.

Audit credits are only spent on keywords that have at least 100 searches a month and that have not been audited before.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # then add your Serper and Gemini keys
```

## The normal loop

```powershell
# 1. Find keywords and write the lists
python main.py --step harvest
python main.py --step volume

# 2. In Google Ads: Keyword Planner > "Get search volume and forecasts".
#    Paste each output\gkp_batches\batch_XX.txt, then download "Historical metrics" as CSV.

# 3. Import the downloads and run everything
python main.py --gkp path\to\folder

# 4. Read output\site_blueprint.md, then repeat from step 2 with the new lists
```

`--gkp` accepts one file or a folder. In a folder it reads every `Keyword Stats*.csv`; newer files win.

### Options

| Option | Purpose |
|---|---|
| `--dry-run` | Show what would run, with no requests and no writes |
| `--budget 50` | Limit new keywords audited (1 Serper credit each, default 100) |
| `--industry dev_ai` | Work on one topic. The CSV still holds every topic |
| `--country gb --language en` | Another market (two-letter country code). Its data is kept in its own folders |
| `--deep` | Harvest extra platform variations |
| `--trends-csv FILE` | Use a downloaded `multiTimeline.csv` if Google Trends blocks requests |
| `--gsc FILE` | Import a Search Console export once your pages are live |
| `--fx-to-usd 0.0107` | Override the exchange rate (otherwise fetched automatically) |

Exit code 2 means the harvest or audit stopped early (quota, credits, or rate limit). Progress is saved, so run it again later. A Google Trends outage only prints a warning, because trends are a small adjustment.

## Verdicts

| Verdict | Meaning |
|---|---|
| `BUILD` | Real tool search, 100+ searches/month even at the low end, difficulty 55 or less |
| `REVIEW` | Would be BUILD, but needs your judgement (medical topics). New medical keywords are not audited; the report lists them under "Medical keywords left out" |
| `TOO_HARD` | Strong sites own page one |
| `NEEDS_VOLUME` | Audited, but not in Keyword Planner data yet |
| `LOW_DEMAND` | May be under 100 searches/month |
| `SKIP` | Not a tool search, a brand search, or answered in one line |

## How the numbers are made

- **Volume:** free Google Ads accounts only show ranges such as 1,000-10,000. Both ends are kept, and the likely value is their geometric mean (3,162).
- **Difficulty (0-100):** 75% authority, 25% saturation. Authority is the popularity of each ranking site (Tranco top-1M list), discounted when its page is not a tool. Saturation is how much of page one is already tools. Higher positions count more.
- **Revenue:** volume x assumed click share at that difficulty x assumed ad rate for the topic. Shown as low / likely / high.
- **Score (0-100):** likely revenue on a log scale, adjusted for trend.
- **Trend:** Google Trends compared with Keyword Planner's year-on-year change. If they disagree it says `conflicting`.

Every constant is in `config.py`. **Ad rates and click shares are assumptions.** Replace `rpm_usd` with your real ad data when you have it. After you import Search Console data, measured click rates replace the assumed ones, and 10+ matching keywords adjust the rest.

## Known limits

- Difficulty does not include backlinks or content quality. Look at page one yourself before building.
- Tranco measures popularity, not SEO strength. A small site with strong links can be underrated.
- The page-type and topic labels come from Gemini and can be wrong.
- Serper does not return AI Overviews or answer boxes here, so check for those by hand.
- Volume within a range is unknown: "1,000-10,000" could be 1,100.
- Revenue covers the listed keyword and its variants only. Real pages also pick up other searches.
- `pytrends` is unmaintained. If it breaks, `--trends-csv` still works and ranking carries on without it.

## Tests

```powershell
python -m pytest
```
