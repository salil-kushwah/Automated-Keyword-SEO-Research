"""Stage 2: Filter keyword demand & 5-year trend direction using Google Trends."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from pytrends import exceptions as pytrends_exceptions
from pytrends.request import TrendReq

import config
from utils.cache import DiskCache


class TrendsRateLimitError(RuntimeError):
    """Raised when Google Trends returns HTTP 429 after exhausting retries."""


def chunk_keywords(keywords: list[dict[str, Any]], batch_size: int = config.TRENDS_BATCH_SIZE) -> list[list[dict[str, Any]]]:
    """Split keyword records into fixed-size batches (max 5 for Google Trends)."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [keywords[i : i + batch_size] for i in range(0, len(keywords), batch_size)]


def make_batch_cache_key(
    batch_keywords: list[str],
    timeframe: str = config.TRENDS_TIMEFRAME,
    geo: str = config.TRENDS_GEO,
) -> dict[str, Any]:
    """Create canonical cache key for a Google Trends 5-keyword batch request."""
    return {
        "keywords": batch_keywords,
        "timeframe": timeframe,
        "geo": geo,
    }


def analyze_interest_series(
    values: list[float],
    growth_threshold: float = config.TREND_SLOPE_GROWTH_THRESHOLD,
    decline_threshold: float = config.TREND_SLOPE_DECLINE_THRESHOLD,
) -> dict[str, Any]:
    """Compute 5-year mean interest (0-100) and normalized linear trend slope."""
    if not values:
        return {
            "avg_interest": 0.0,
            "peak_interest": 0.0,
            "trend_slope_value": 0.0,
            "trend_slope": "stable",
        }

    clean = [max(0.0, min(100.0, float(v))) for v in values]
    n = len(clean)
    avg = sum(clean) / n
    peak = max(clean)

    if n < 2 or avg == 0.0:
        return {
            "avg_interest": round(avg, 2),
            "peak_interest": round(peak, 2),
            "trend_slope_value": 0.0,
            "trend_slope": "stable",
        }

    # Linear regression over normalized time t in [0.0, 1.0].
    xs = [i / (n - 1) for i in range(n)]
    x_mean = 0.5
    numerator = sum((x - x_mean) * (y - avg) for x, y in zip(xs, clean))
    denominator = sum((x - x_mean) ** 2 for x in xs)
    raw_slope = numerator / denominator if denominator > 0 else 0.0
    normalized_slope = raw_slope / avg

    if normalized_slope > growth_threshold:
        label = "growing"
    elif normalized_slope < decline_threshold:
        label = "declining"
    else:
        label = "stable"

    return {
        "avg_interest": round(avg, 2),
        "peak_interest": round(peak, 2),
        "trend_slope_value": round(normalized_slope, 4),
        "trend_slope": label,
    }


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / TooManyRequestsError from pytrends or requests."""
    if isinstance(exc, pytrends_exceptions.TooManyRequestsError):
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    return "429" in str(exc)


def _extract_series_payload(df: pd.DataFrame, batch_keywords: list[str]) -> dict[str, list[float]]:
    """Convert a pytrends interest_over_time DataFrame to JSON-serializable lists."""
    if df is None or df.empty:
        return {kw: [] for kw in batch_keywords}

    work_df = df.drop(columns=["isPartial"], errors="ignore")
    series_map: dict[str, list[float]] = {}
    for kw in batch_keywords:
        if kw in work_df.columns:
            col = pd.to_numeric(work_df[kw], errors="coerce").fillna(0.0)
            series_map[kw] = [float(v) for v in col.tolist()]
        else:
            series_map[kw] = []
    return series_map


def default_trendreq_factory() -> TrendReq:
    """Construct TrendReq without retries/backoff_factor to avoid urllib3 v2 crash."""
    return TrendReq(hl=config.TRENDS_HL, tz=config.TRENDS_TZ)


def fetch_trends_batch(
    batch_keywords: list[str],
    cache: DiskCache,
    trendreq_client: TrendReq | None = None,
    trendreq_factory: Callable[[], TrendReq] = default_trendreq_factory,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
) -> tuple[dict[str, list[float]], bool, TrendReq | None]:
    """Fetch 5-year US interest series for up to 5 keywords with MD5 caching & backoff."""
    cache_key = make_batch_cache_key(batch_keywords)
    cached = cache.get(cache_key)
    if isinstance(cached, dict) and "series" in cached:
        return cached["series"], True, trendreq_client

    client = trendreq_client or trendreq_factory()
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        if delay_sec > 0:
            time.sleep(delay_sec)
        try:
            client.build_payload(
                kw_list=batch_keywords,
                timeframe=config.TRENDS_TIMEFRAME,
                geo=config.TRENDS_GEO,
            )
            df = client.interest_over_time()
            series_map = _extract_series_payload(df, batch_keywords)
            cache.set(
                cache_key,
                {"series": series_map},
                metadata={
                    "timeframe": config.TRENDS_TIMEFRAME,
                    "geo": config.TRENDS_GEO,
                },
            )
            return series_map, False, client
        except Exception as exc:  # noqa: BLE001 - handle pytrends/requests 429 cleanly
            last_exc = exc
            if not _is_rate_limit_error(exc):
                raise
            if attempt >= max_retries:
                raise TrendsRateLimitError(
                    f"Google Trends 429 rate limit persisted after {max_retries} retries"
                ) from exc
            wait_sec = backoff_base_sec * (2**attempt)
            time.sleep(wait_sec)

    raise TrendsRateLimitError("Google Trends batch failed") from last_exc


def _load_raw_keywords(input_path: Path) -> list[dict[str, Any]]:
    """Load Stage 1 keywords from `1_raw_keywords.json`."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 1 output not found at {input_path}. Run step 1 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    raw_items = data.get("keywords", []) if isinstance(data, dict) else data
    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, str):
            normalized.append({"keyword": item.strip().lower(), "seed": "", "modifier": ""})
        elif isinstance(item, dict) and item.get("keyword"):
            normalized.append(item)
    return normalized


def _build_output_payload(
    records: list[dict[str, Any]],
    total_input: int,
    completed_batches: int,
    total_batches: int,
    cache_hits: int,
    network_calls: int,
    partial: bool,
    min_avg_interest: float,
) -> dict[str, Any]:
    """Build and sort the Stage 2 JSON output payload."""
    trend_rank = {"growing": 2, "stable": 1, "declining": 0}
    surviving = [
        rec for rec in records if rec["avg_interest"] >= min_avg_interest
    ]
    surviving.sort(
        key=lambda r: (
            r["avg_interest"],
            trend_rank.get(r["trend_slope"], 0),
            r["trend_slope_value"],
        ),
        reverse=True,
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "partial": partial,
        "completed_batches": completed_batches,
        "total_batches": total_batches,
        "total_input_keywords": total_input,
        "filtered_out_count": len(records) - len(surviving),
        "surviving_count": len(surviving),
        "cache_hits": cache_hits,
        "network_calls": network_calls,
        "min_avg_interest": min_avg_interest,
        "candidates": surviving,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_trends_filter(
    input_path: Path | None = None,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    min_avg_interest: float = config.MIN_AVG_INTEREST,
    trendreq_factory: Callable[[], TrendReq] = default_trendreq_factory,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
) -> dict[str, Any]:
    """Run Stage 2 Google Trends filtering with graceful 429 progress saving."""
    in_file = Path(input_path or config.RAW_KEYWORDS_PATH)
    out_file = Path(output_path or config.TREND_FILTERED_PATH)
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="trends")

    raw_keywords = _load_raw_keywords(in_file)
    batches = chunk_keywords(raw_keywords, batch_size=config.TRENDS_BATCH_SIZE)

    evaluated: list[dict[str, Any]] = []
    cache_hits = 0
    network_calls = 0
    completed_batches = 0
    client: TrendReq | None = None
    hit_rate_limit = False

    for batch in batches:
        batch_kws = [item["keyword"] for item in batch]
        try:
            series_map, from_cache, client = fetch_trends_batch(
                batch_keywords=batch_kws,
                cache=cache,
                trendreq_client=client,
                trendreq_factory=trendreq_factory,
                delay_sec=delay_sec,
                max_retries=max_retries,
                backoff_base_sec=backoff_base_sec,
            )
        except TrendsRateLimitError:
            hit_rate_limit = True
            partial_payload = _build_output_payload(
                records=evaluated,
                total_input=len(raw_keywords),
                completed_batches=completed_batches,
                total_batches=len(batches),
                cache_hits=cache_hits,
                network_calls=network_calls,
                partial=True,
                min_avg_interest=min_avg_interest,
            )
            _write_json(out_file, partial_payload)
            return partial_payload

        if from_cache:
            cache_hits += 1
        else:
            network_calls += 1
        completed_batches += 1

        for item in batch:
            kw = item["keyword"]
            metrics = analyze_interest_series(series_map.get(kw, []))
            evaluated.append(
                {
                    "keyword": kw,
                    "seed": item.get("seed", ""),
                    "modifier": item.get("modifier", ""),
                    "source_queries": item.get("source_queries", []),
                    **metrics,
                }
            )

    payload = _build_output_payload(
        records=evaluated,
        total_input=len(raw_keywords),
        completed_batches=completed_batches,
        total_batches=len(batches),
        cache_hits=cache_hits,
        network_calls=network_calls,
        partial=hit_rate_limit,
        min_avg_interest=min_avg_interest,
    )
    _write_json(out_file, payload)
    return payload

