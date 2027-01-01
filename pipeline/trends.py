"""Google Trends, used only for direction and seasonality. Demand comes from Keyword Planner."""

from __future__ import annotations

import csv
import io
import re
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

import config
from utils.cache import DiskCache
from utils.storage import atomic_write_json, load_json

Series = list[tuple[str, float]]  # (ISO date of the week, 0-100 interest)
_REGION_SUFFIX_RE = re.compile(r":\s*\([^)]+\)\s*$")


class TrendsUnavailableError(RuntimeError):
    """Google Trends is rate limiting us or has changed."""


def analyze_series(series: Series) -> dict[str, Any]:
    """Compare the last 52 weeks with the 52 before, and find months that run hot."""
    values = [v for _, v in series]
    result: dict[str, Any] = {"trend": "unknown", "change_pct": None, "peak_months": []}
    window = values[-104:]
    if len(window) < 104 or sum(v > 0 for v in window) < config.TREND_MIN_NONZERO_WEEKS:
        return result
    previous = sum(window[:52]) / 52
    recent = sum(window[52:]) / 52
    if previous <= 0:
        return {**result, "trend": "growing"}
    change = (recent - previous) / previous
    threshold = config.TREND_CHANGE_THRESHOLD
    result["trend"] = "growing" if change >= threshold else "declining" if change <= -threshold else "stable"
    result["change_pct"] = round(change * 100, 1)

    by_month: dict[int, list[float]] = defaultdict(list)
    for day, value in series[-156:]:
        by_month[date.fromisoformat(day).month].append(value)
    averages = {month: sum(v) / len(v) for month, v in by_month.items()}
    overall = sum(averages.values()) / len(averages)
    result["peak_months"] = sorted(m for m, avg in averages.items() if overall > 0 and avg >= 1.4 * overall)
    return result


def fetch_pytrends_series(keyword: str, geo: str, hl: str) -> Series:
    """Fetch one keyword alone, so a popular neighbour cannot flatten it to zero."""
    from pytrends.request import TrendReq

    client = TrendReq(hl=hl, tz=config.TRENDS_TZ, timeout=(10, 25))
    client.build_payload(kw_list=[keyword], timeframe=config.TRENDS_TIMEFRAME, geo=geo)
    frame = client.interest_over_time()
    if frame is None or frame.empty or keyword not in frame.columns:
        return []
    if "isPartial" in frame.columns:
        frame = frame[~frame["isPartial"].astype(bool)]
    return [(index.date().isoformat(), float(value)) for index, value in frame[keyword].items()]


def parse_trends_csv(path: Path) -> dict[str, Series]:
    """Parse a Google Trends `multiTimeline.csv` export."""
    rows = list(csv.reader(io.StringIO(Path(path).read_text(encoding="utf-8-sig"))))
    header = next((i for i, r in enumerate(rows) if len(r) >= 2 and r[0].strip().lower() in {"week", "day"}), None)
    if header is None:
        raise ValueError(f"{path} is not a weekly Google Trends export (no 'Week' column).")
    names = [_REGION_SUFFIX_RE.sub("", c).strip().lower() for c in rows[header][1:]]
    result: dict[str, Series] = {name: [] for name in names if name}
    for row in rows[header + 1 :]:
        for name, cell in zip(names, row[1:]):
            text = cell.strip()
            if name and text:
                result[name].append((row[0].strip(), 0.5 if text == "<1" else float(text)))
    return result


def run_trends(
    workspace: config.Workspace,
    keywords: list[str],
    *,
    trends_csv: Path | None = None,
    limit: int = config.TRENDS_MAX_PER_RUN,
    fetch: Callable[[str, str, str], Series] = fetch_pytrends_series,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    backoff_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
) -> dict[str, Any]:
    """Fill in missing directions for `keywords`. Stops early, without failing, if Google blocks us."""
    stored: dict[str, Any] = load_json(workspace.trends, {}).get("keywords", {})
    today = datetime.now(timezone.utc).date()
    updated = 0
    stopped_reason: str | None = None

    def _store(keyword: str, series: Series, source: str) -> None:
        nonlocal updated
        stored[keyword] = {**analyze_series(series), "source": source, "checked_on": today.isoformat()}
        updated += 1

    if trends_csv is not None:
        for keyword, series in parse_trends_csv(trends_csv).items():
            _store(keyword, series, "trends_csv")
    else:
        cache = DiskCache(config.CACHE_DIR, namespace="trends")
        max_age = config.get_cache_max_age_days("trends") or 30
        geo, hl = workspace.gl.upper(), f"{workspace.hl}-{workspace.gl.upper()}"
        due = [
            k
            for k in keywords
            if k not in stored or (today - date.fromisoformat(stored[k]["checked_on"])).days > max_age
        ][:limit]
        for keyword in due:
            key = {"solo": keyword, "timeframe": config.TRENDS_TIMEFRAME, "geo": geo}
            cached = cache.get(key)
            if cached is not None:
                _store(keyword, [(d, v) for d, v in cached], "google_trends")
                continue
            try:
                series = _fetch_with_retry(fetch, keyword, geo, hl, delay_sec, backoff_sec)
            except TrendsUnavailableError as exc:
                stopped_reason = str(exc)
                break
            if series:
                cache.set(key, series)
            _store(keyword, series, "google_trends")

    atomic_write_json(workspace.trends, {"schema_version": config.DATA_SCHEMA_VERSION, "keywords": stored})
    return {"updated": updated, "stored": len(stored), "stopped_reason": stopped_reason}


def _fetch_with_retry(
    fetch: Callable[[str, str, str], Series],
    keyword: str,
    geo: str,
    hl: str,
    delay_sec: float,
    backoff_sec: float,
) -> Series:
    for attempt in range(config.TRENDS_MAX_RETRIES + 1):
        time.sleep(delay_sec)
        try:
            return fetch(keyword, geo, hl)
        except Exception as exc:  # noqa: BLE001 - pytrends is unmaintained and can fail in any way
            temporary = "429" in str(exc) or isinstance(exc, (requests.Timeout, requests.ConnectionError))
            if not temporary or attempt == config.TRENDS_MAX_RETRIES:
                raise TrendsUnavailableError(
                    f"Google Trends stopped responding ({type(exc).__name__}: {str(exc)[:120]}). Try later, or "
                    "export multiTimeline.csv from trends.google.com and pass --trends-csv."
                ) from exc
            time.sleep(backoff_sec * 2**attempt)
    raise AssertionError("unreachable")
