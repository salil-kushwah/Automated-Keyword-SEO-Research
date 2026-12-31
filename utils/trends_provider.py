"""Swappable Google Trends provider abstraction isolating the archived `pytrends` library."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd
import requests
from pytrends import exceptions as pytrends_exceptions
from pytrends.request import TrendReq

import config

_REGION_SUFFIX_RE = re.compile(r":\s*\([^)]+\)\s*$")
_TIME_COL_HEADERS = {"week", "day", "date", "month", "time", "timeframe"}


class TrendsProviderError(RuntimeError):
    """Raised with an actionable message when the Trends provider fails cleanly."""


def is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / TooManyRequestsError from pytrends or requests."""
    if isinstance(exc, pytrends_exceptions.TooManyRequestsError):
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    return "429" in str(exc)


def is_transient_network_error(exc: Exception) -> bool:
    """Detect transient timeout/connection errors from Google Trends."""
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "connection aborted" in msg


def format_pytrends_failure_message(exc: Exception) -> str:
    """Explain why pytrends likely failed and how to switch to a Trends CSV backup."""
    return (
        "Google Trends request failed via pytrends (note: pytrends is archived upstream "
        "and Google Trends endpoint or payload changes can break it). Retry later or export "
        "a Google Trends CSV (e.g. multiTimeline.csv) and pass `--trends-csv <path>` as backup. "
        f"Underlying error ({type(exc).__name__}): {exc}"
    )


@runtime_checkable
class TrendsProvider(Protocol):
    """Protocol for fetching historical relative search interest series."""

    def fetch_interest_over_time(
        self,
        keywords: list[str],
        timeframe: str,
        geo: str,
    ) -> tuple[dict[str, list[float]], bool]:
        """Return `(series_map, is_empty)` using complete weekly points where available."""
        ...


def extract_complete_series_from_df(
    df: pd.DataFrame | None,
    kw_list: list[str],
) -> tuple[dict[str, list[float]], bool]:
    """Convert an `interest_over_time` DataFrame to complete-week series lists.

    Returns `(series_map, is_empty)`. When `df` is None or empty, `is_empty=True` so
    callers avoid caching transient failures as zero demand.
    """
    if df is None or df.empty:
        return {kw: [] for kw in kw_list}, True

    work_df = df
    if "isPartial" in work_df.columns:
        complete_mask = ~work_df["isPartial"].astype(bool)
        if complete_mask.any():
            work_df = work_df.loc[complete_mask]
        work_df = work_df.drop(columns=["isPartial"], errors="ignore")

    if work_df.empty:
        return {kw: [] for kw in kw_list}, True

    series_map: dict[str, list[float]] = {}
    for kw in kw_list:
        if kw in work_df.columns:
            col = pd.to_numeric(work_df[kw], errors="coerce").fillna(0.0)
            series_map[kw] = [float(v) for v in col.tolist()]
        else:
            series_map[kw] = []
    return series_map, False


class PytrendsProvider:
    """Default `TrendsProvider` backed by `pytrends.request.TrendReq`."""

    source_name = "google_trends"
    is_local = False

    def __init__(
        self,
        hl: str = config.TRENDS_HL,
        tz: int = config.TRENDS_TZ,
        timeout: tuple[int, int] = (10, 25),
    ) -> None:
        self.hl = hl
        self.tz = tz
        self.timeout = timeout
        self._client: TrendReq | None = None

    def _get_client(self) -> TrendReq:
        if self._client is None:
            self._client = TrendReq(hl=self.hl, tz=self.tz, timeout=self.timeout)
        return self._client

    def reset(self) -> None:
        """Force fresh cookie/session initialization on transient network failures."""
        self._client = None

    def fetch_interest_over_time(
        self,
        keywords: list[str],
        timeframe: str,
        geo: str,
    ) -> tuple[dict[str, list[float]], bool]:
        try:
            client = self._get_client()
            client.build_payload(kw_list=keywords, timeframe=timeframe, geo=geo)
            df = client.interest_over_time()
            return extract_complete_series_from_df(df, keywords)
        except Exception as exc:  # noqa: BLE001 - wrap archived pytrends failures cleanly
            if is_rate_limit_error(exc) or is_transient_network_error(exc):
                raise
            raise TrendsProviderError(format_pytrends_failure_message(exc)) from exc


def _normalize_trend_keyword(text: str) -> str:
    stripped = _REGION_SUFFIX_RE.sub("", str(text or "")).strip().lower()
    return " ".join(stripped.split())


def _parse_trend_value(raw: str | float | int | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text == "<1":
        return 0.5
    text = text.replace(",", "")
    try:
        return max(0.0, min(100.0, float(text)))
    except ValueError:
        return None


def _read_text_with_fallback(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def parse_trends_csv(path: Path) -> dict[str, list[float]]:
    """Parse a Google Trends `multiTimeline.csv` export or `keyword,avg_interest` backup CSV."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Trends CSV file not found: {csv_path}")

    text = _read_text_with_fallback(csv_path)
    rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    if not rows:
        raise TrendsProviderError(f"Trends CSV is empty: {csv_path}")

    series_by_kw: dict[str, list[float]] = {}

    # 1) Look for standard Google Trends multiTimeline header: Week/Day/Date/Month, kw1, kw2...
    timeline_idx: int | None = None
    for idx, row in enumerate(rows):
        first_cell = row[0].strip().lower()
        if first_cell in _TIME_COL_HEADERS and len(row) >= 2:
            timeline_idx = idx
            break

    if timeline_idx is not None:
        header = rows[timeline_idx]
        col_keys = [_normalize_trend_keyword(col) for col in header[1:]]
        for key in col_keys:
            if key:
                series_by_kw.setdefault(key, [])
        for data_row in rows[timeline_idx + 1 :]:
            if len(data_row) < 2:
                continue
            for col_offset, key in enumerate(col_keys, start=1):
                if not key or col_offset >= len(data_row):
                    continue
                val = _parse_trend_value(data_row[col_offset])
                if val is not None:
                    series_by_kw[key].append(val)
        series_by_kw = {k: v for k, v in series_by_kw.items() if v}
        if not series_by_kw:
            raise TrendsProviderError(f"No numeric keyword series found in Trends CSV: {csv_path}")
        return series_by_kw

    # 2) Fallback: summary CSV with `keyword` + (`weekly_series`/`series` or `avg_interest`)
    header_idx: int | None = None
    for idx, row in enumerate(rows):
        lowered = [c.strip().lower() for c in row]
        if "keyword" in lowered:
            header_idx = idx
            break
    if header_idx is None:
        raise TrendsProviderError(
            f"Unrecognized Trends CSV format in {csv_path}; expected Google Trends "
            "`Week,<keyword>...` columns or a `keyword,avg_interest` table."
        )

    headers = [c.strip().lower() for c in rows[header_idx]]
    kw_col = headers.index("keyword")
    series_col = next((i for i, h in enumerate(headers) if h in {"weekly_series", "series"}), None)
    avg_col = next((i for i, h in enumerate(headers) if h in {"avg_interest", "interest"}), None)
    for data_row in rows[header_idx + 1 :]:
        if kw_col >= len(data_row):
            continue
        kw = _normalize_trend_keyword(data_row[kw_col])
        if not kw:
            continue
        parsed_vals: list[float] = []
        if series_col is not None and series_col < len(data_row) and data_row[series_col].strip():
            raw_series = data_row[series_col].strip()
            if raw_series.startswith("["):
                try:
                    loaded = json.loads(raw_series)
                    if isinstance(loaded, list):
                        parsed_vals = [float(v) for v in loaded]
                except (ValueError, TypeError):
                    parsed_vals = []
            if not parsed_vals:
                for token in re.split(r"[;|,\s]+", raw_series):
                    val = _parse_trend_value(token)
                    if val is not None:
                        parsed_vals.append(val)
        elif avg_col is not None and avg_col < len(data_row):
            val = _parse_trend_value(data_row[avg_col])
            if val is not None:
                parsed_vals = [val]
        if parsed_vals:
            series_by_kw[kw] = parsed_vals

    if not series_by_kw:
        raise TrendsProviderError(f"No usable Trends rows found in CSV: {csv_path}")
    return series_by_kw


class CsvTrendsProvider:
    """Offline backup `TrendsProvider` backed by exported Google Trends CSV series."""

    source_name = "trends_csv"
    is_local = True

    def __init__(self, series_by_keyword: dict[str, list[float]]) -> None:
        self._series: dict[str, list[float]] = {
            _normalize_trend_keyword(k): [float(v) for v in vals]
            for k, vals in series_by_keyword.items()
            if _normalize_trend_keyword(k) and vals
        }

    @classmethod
    def from_csv(cls, path: Path) -> CsvTrendsProvider:
        """Load a `CsvTrendsProvider` from a Google Trends CSV export file."""
        return cls(parse_trends_csv(path))

    def reset(self) -> None:
        """No-op reset hook matching `PytrendsProvider`."""

    def fetch_interest_over_time(
        self,
        keywords: list[str],
        timeframe: str,
        geo: str,
    ) -> tuple[dict[str, list[float]], bool]:
        del timeframe, geo  # CSV series already reflects the exported timeframe and region.
        result: dict[str, list[float]] = {}
        any_present = False
        for kw in keywords:
            norm_kw = _normalize_trend_keyword(kw)
            vals = self._series.get(norm_kw, [])
            result[kw] = list(vals)
            if vals:
                any_present = True
        return result, (not any_present)

