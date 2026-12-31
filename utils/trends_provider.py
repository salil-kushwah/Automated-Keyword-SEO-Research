"""Swappable Google Trends provider abstraction isolating the archived `pytrends` library."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd
from pytrends.request import TrendReq

import config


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
        client = self._get_client()
        client.build_payload(kw_list=keywords, timeframe=timeframe, geo=geo)
        df = client.interest_over_time()
        return extract_complete_series_from_df(df, keywords)

