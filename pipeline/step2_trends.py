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
    """Split keyword records into fixed-size batches (4 candidates + 1 benchmark = 5 max)."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [keywords[i : i + batch_size] for i in range(0, len(keywords), batch_size)]


def make_batch_cache_key(
    batch_keywords: list[str],
    timeframe: str = config.TRENDS_TIMEFRAME,
    geo: str = config.TRENDS_GEO,
    benchmark_keyword: str = config.TRENDS_BENCHMARK_KEYWORD,
) -> dict[str, Any]:
    """Create canonical cache key for a benchmarked Google Trends batch request."""
    return {
        "keywords": batch_keywords,
        "benchmark": benchmark_keyword,
        "timeframe": timeframe,
        "geo": geo,
    }


def compute_normalized_interest(candidate_avg: float, benchmark_avg: float) -> float:
    """Scale candidate avg_interest relative to the fixed benchmark (benchmark=50.0, max=100.0)."""
    if benchmark_avg > 0:
        return min(100.0, round((candidate_avg / benchmark_avg) * 50.0, 2))
    return round(candidate_avg, 2)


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
    benchmark_keyword: str = config.TRENDS_BENCHMARK_KEYWORD,
) -> tuple[dict[str, list[float]], bool, TrendReq | None]:
    """Fetch 5-year US interest series for up to 4 keywords + benchmark with MD5 caching."""
    cache_key = make_batch_cache_key(
        batch_keywords, benchmark_keyword=benchmark_keyword
    )
    cached = cache.get(cache_key)
    if isinstance(cached, dict) and "series" in cached:
        return cached["series"], True, trendreq_client

    kw_list = list(dict.fromkeys([*batch_keywords, benchmark_keyword])) if benchmark_keyword else list(batch_keywords)
    client = trendreq_client or trendreq_factory()
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        if delay_sec > 0:
            time.sleep(delay_sec)
        try:
            client.build_payload(
                kw_list=kw_list,
                timeframe=config.TRENDS_TIMEFRAME,
                geo=config.TRENDS_GEO,
            )
            df = client.interest_over_time()
            series_map = _extract_series_payload(df, kw_list)
            cache.set(
                cache_key,
                {"series": series_map, "benchmark_keyword": benchmark_keyword},
                metadata={
                    "timeframe": config.TRENDS_TIMEFRAME,
                    "geo": config.TRENDS_GEO,
                    "benchmark_keyword": benchmark_keyword,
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
    rescued_count: int = 0,
) -> dict[str, Any]:
    """Build and sort the Stage 2 JSON output payload."""
    trend_rank = {"growing": 2, "stable": 1, "declining": 0}
    surviving = [
        rec
        for rec in records
        if rec.get("normalized_interest", rec["avg_interest"]) >= min_avg_interest
    ]
    surviving.sort(
        key=lambda r: (
            r.get("normalized_interest", r["avg_interest"]),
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
        "rescued_count": rescued_count,
        "cache_hits": cache_hits,
        "network_calls": network_calls,
        "min_avg_interest": min_avg_interest,
        "candidates": surviving,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _evaluate_batches(
    batches: list[list[dict[str, Any]]],
    *,
    cache: DiskCache,
    client: TrendReq | None,
    trendreq_factory: Callable[[], TrendReq],
    delay_sec: float,
    max_retries: int,
    backoff_base_sec: float,
    min_avg_interest: float,
    masked_sibling_peak: float,
    benchmark_keyword: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int, int, int, TrendReq | None, bool]:
    """Evaluate benchmarked batches and detect candidates masked by high-peak siblings."""
    evaluated_map: dict[str, dict[str, Any]] = {}
    masked_items: list[dict[str, Any]] = []
    completed = 0
    cache_hits = 0
    network_calls = 0
    active_client = client

    for batch in batches:
        batch_kws = [item["keyword"] for item in batch]
        try:
            series_map, from_cache, active_client = fetch_trends_batch(
                batch_keywords=batch_kws,
                cache=cache,
                trendreq_client=active_client,
                trendreq_factory=trendreq_factory,
                delay_sec=delay_sec,
                max_retries=max_retries,
                backoff_base_sec=backoff_base_sec,
                benchmark_keyword=benchmark_keyword,
            )
        except TrendsRateLimitError:
            return (
                evaluated_map,
                masked_items,
                completed,
                cache_hits,
                network_calls,
                active_client,
                True,
            )

        if from_cache:
            cache_hits += 1
        else:
            network_calls += 1
        completed += 1

        benchmark_metrics = analyze_interest_series(series_map.get(benchmark_keyword, []))
        benchmark_avg = benchmark_metrics["avg_interest"]

        batch_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
        max_candidate_peak = 0.0
        for item in batch:
            kw = item["keyword"]
            metrics = analyze_interest_series(series_map.get(kw, []))
            normalized_interest = compute_normalized_interest(
                metrics["avg_interest"], benchmark_avg
            )
            max_candidate_peak = max(max_candidate_peak, metrics["peak_interest"])
            record = {
                "keyword": kw,
                "seed": item.get("seed", ""),
                "modifier": item.get("modifier", ""),
                "source_queries": item.get("source_queries", []),
                **metrics,
                "normalized_interest": normalized_interest,
                "benchmark_keyword": benchmark_keyword,
                "benchmark_avg_interest": benchmark_avg,
            }
            evaluated_map[kw] = record
            batch_records.append((item, record))

        if max_candidate_peak >= masked_sibling_peak:
            for item, record in batch_records:
                if (
                    record["normalized_interest"] < min_avg_interest
                    and record["peak_interest"] < masked_sibling_peak
                ):
                    masked_items.append(item)

    return (
        evaluated_map,
        masked_items,
        completed,
        cache_hits,
        network_calls,
        active_client,
        False,
    )


def run_trends_filter(
    input_path: Path | None = None,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    min_avg_interest: float = config.MIN_AVG_INTEREST,
    trendreq_factory: Callable[[], TrendReq] = default_trendreq_factory,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
    rescue_passes: int = config.TRENDS_RESCUE_PASSES,
    masked_sibling_peak: float = config.TRENDS_MASKED_SIBLING_PEAK,
    benchmark_keyword: str = config.TRENDS_BENCHMARK_KEYWORD,
) -> dict[str, Any]:
    """Run Stage 2 Google Trends filtering with benchmark normalization & 429 resume."""
    in_file = Path(input_path or config.RAW_KEYWORDS_PATH)
    out_file = Path(output_path or config.TREND_FILTERED_PATH)
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="trends")

    raw_keywords = _load_raw_keywords(in_file)
    batches = chunk_keywords(raw_keywords, batch_size=config.TRENDS_BATCH_SIZE)

    (
        evaluated_map,
        masked_items,
        completed_batches,
        cache_hits,
        network_calls,
        client,
        hit_rate_limit,
    ) = _evaluate_batches(
        batches,
        cache=cache,
        client=None,
        trendreq_factory=trendreq_factory,
        delay_sec=delay_sec,
        max_retries=max_retries,
        backoff_base_sec=backoff_base_sec,
        min_avg_interest=min_avg_interest,
        masked_sibling_peak=masked_sibling_peak,
        benchmark_keyword=benchmark_keyword,
    )

    total_batches = len(batches)
    rescued_count = 0

    if not hit_rate_limit and rescue_passes > 0 and masked_items:
        pending_rescue = masked_items
        for _ in range(rescue_passes):
            if not pending_rescue:
                break
            rescue_batches = chunk_keywords(
                pending_rescue, batch_size=config.TRENDS_BATCH_SIZE
            )
            total_batches += len(rescue_batches)
            (
                rescue_map,
                next_masked,
                r_completed,
                r_hits,
                r_calls,
                client,
                hit_rate_limit,
            ) = _evaluate_batches(
                rescue_batches,
                cache=cache,
                client=client,
                trendreq_factory=trendreq_factory,
                delay_sec=delay_sec,
                max_retries=max_retries,
                backoff_base_sec=backoff_base_sec,
                min_avg_interest=min_avg_interest,
                masked_sibling_peak=masked_sibling_peak,
                benchmark_keyword=benchmark_keyword,
            )
            completed_batches += r_completed
            cache_hits += r_hits
            network_calls += r_calls

            for kw, new_rec in rescue_map.items():
                prev_rec = evaluated_map.get(kw)
                if prev_rec is None or new_rec["normalized_interest"] > prev_rec["normalized_interest"]:
                    if (
                        prev_rec is not None
                        and prev_rec["normalized_interest"] < min_avg_interest
                        and new_rec["normalized_interest"] >= min_avg_interest
                    ):
                        rescued_count += 1
                    new_rec["rescued_from_batch_masking"] = True
                    evaluated_map[kw] = new_rec

            if hit_rate_limit:
                break
            pending_rescue = next_masked

    payload = _build_output_payload(
        records=list(evaluated_map.values()),
        total_input=len(raw_keywords),
        completed_batches=completed_batches,
        total_batches=total_batches,
        cache_hits=cache_hits,
        network_calls=network_calls,
        partial=hit_rate_limit,
        min_avg_interest=min_avg_interest,
        rescued_count=rescued_count,
    )
    _write_json(out_file, payload)
    return payload

