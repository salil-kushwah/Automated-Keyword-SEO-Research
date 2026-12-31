"""Stage 2: Per-industry Google Trends demand & trend direction filter."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests
from pytrends import exceptions as pytrends_exceptions
from pytrends.request import TrendReq

import config
from utils.cache import DiskCache


class TrendsRateLimitError(RuntimeError):
    """Raised when Google Trends returns HTTP 429 after exhausting retries."""


def chunk_keywords(
    keywords: list[dict[str, Any]],
    batch_size: int = config.TRENDS_BATCH_SIZE,
) -> list[list[dict[str, Any]]]:
    """Split keyword records into fixed-size batches (4 candidates + 1 benchmark = 5 max)."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [keywords[i : i + batch_size] for i in range(0, len(keywords), batch_size)]


def make_batch_cache_key(
    batch_keywords: list[str],
    timeframe: str = config.TRENDS_TIMEFRAME,
    geo: str = config.TRENDS_GEO,
    benchmark_keyword: str = config.DEFAULT_TRENDS_BENCHMARK,
) -> dict[str, Any]:
    """Create canonical cache key for a benchmarked Google Trends batch request."""
    return {
        "keywords": batch_keywords,
        "benchmark": benchmark_keyword,
        "timeframe": timeframe,
        "geo": geo,
    }


def compute_normalized_interest(candidate_avg: float, benchmark_avg: float) -> float:
    """Scale candidate avg_interest relative to its industry benchmark (benchmark=50.0, max=100.0)."""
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


def _is_transient_network_error(exc: Exception) -> bool:
    """Detect transient timeout/connection errors from Google Trends."""
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "connection aborted" in msg


def _extract_series_payload(df: pd.DataFrame, kw_list: list[str]) -> dict[str, list[float]]:
    """Convert a pytrends interest_over_time DataFrame to JSON-serializable lists."""
    if df is None or df.empty:
        return {kw: [] for kw in kw_list}

    work_df = df.drop(columns=["isPartial"], errors="ignore")
    series_map: dict[str, list[float]] = {}
    for kw in kw_list:
        if kw in work_df.columns:
            col = pd.to_numeric(work_df[kw], errors="coerce").fillna(0.0)
            series_map[kw] = [float(v) for v in col.tolist()]
        else:
            series_map[kw] = []
    return series_map


def default_trendreq_factory() -> TrendReq:
    """Construct TrendReq without retries/backoff_factor to avoid urllib3 v2 crash."""
    return TrendReq(hl=config.TRENDS_HL, tz=config.TRENDS_TZ, timeout=(10, 25))


def fetch_trends_batch(
    batch_keywords: list[str],
    cache: DiskCache,
    trendreq_client: TrendReq | None = None,
    trendreq_factory: Callable[[], TrendReq] = default_trendreq_factory,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
    benchmark_keyword: str = config.DEFAULT_TRENDS_BENCHMARK,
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
        except Exception as exc:  # noqa: BLE001 - handle pytrends/requests 429 & transient timeouts
            last_exc = exc
            is_rl = _is_rate_limit_error(exc)
            is_net = _is_transient_network_error(exc)
            if not (is_rl or is_net):
                raise
            if attempt >= max_retries:
                raise TrendsRateLimitError(
                    f"Google Trends request failed after {max_retries} retries: {exc}"
                ) from exc
            time.sleep(backoff_base_sec * (2**attempt))
            if is_net:
                client = trendreq_factory()

    raise TrendsRateLimitError("Google Trends batch failed") from last_exc


def load_raw_keywords(
    input_path: Path,
    industry: str = "all",
) -> list[dict[str, Any]]:
    """Load Stage 1 keywords from JSON, optionally filtering by `industry`."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 1 output not found at {input_path}. Run step 1 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    raw_items = data.get("keywords", []) if isinstance(data, dict) else data
    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, str):
            rec = {"keyword": item.strip().lower(), "industry": "general", "seed": "", "modifier": ""}
        elif isinstance(item, dict) and item.get("keyword"):
            rec = {
                **item,
                "industry": str(item.get("industry") or "general"),
            }
        else:
            continue
        if industry != "all" and rec["industry"] != industry:
            continue
        normalized.append(rec)
    return normalized


def group_keywords_by_industry(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group keyword records by `"industry"` while preserving order."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec.get("industry") or "general")].append(rec)
    return dict(grouped)


def _build_output_payload(
    records: list[dict[str, Any]],
    total_input: int,
    completed_batches: int,
    total_batches: int,
    cache_hits: int,
    network_calls: int,
    partial: bool,
    min_avg_interest: float,
    industry_filter: str = "all",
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
    by_industry: dict[str, int] = defaultdict(int)
    for rec in surviving:
        by_industry[str(rec.get("industry") or "general")] += 1

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "industry_filter": industry_filter,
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
        "industries_summary": dict(sorted(by_industry.items())),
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
                "industry": item.get("industry", "general"),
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
    industry: str = "all",
    min_avg_interest: float = config.MIN_AVG_INTEREST,
    trendreq_factory: Callable[[], TrendReq] = default_trendreq_factory,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
    rescue_passes: int = config.TRENDS_RESCUE_PASSES,
    masked_sibling_peak: float = config.TRENDS_MASKED_SIBLING_PEAK,
    benchmark_keyword: str | None = None,
) -> dict[str, Any]:
    """Run Stage 2 per-industry benchmarked Google Trends filtering with 429 resume."""
    in_file = Path(input_path or config.RAW_KEYWORDS_PATH)
    out_file = Path(output_path or config.TREND_FILTERED_PATH)
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="trends")

    raw_keywords = load_raw_keywords(in_file, industry=industry)
    grouped = group_keywords_by_industry(raw_keywords)

    all_evaluated: dict[str, dict[str, Any]] = {}
    completed_batches = 0
    total_batches = sum(
        len(chunk_keywords(items, batch_size=config.TRENDS_BATCH_SIZE))
        for items in grouped.values()
    )
    cache_hits = 0
    network_calls = 0
    rescued_count = 0
    client: TrendReq | None = None
    hit_rate_limit = False

    for industry_key, group_items in grouped.items():
        active_benchmark = (
            benchmark_keyword
            if benchmark_keyword is not None
            else config.get_industry_benchmark(industry_key)
        )
        batches = chunk_keywords(group_items, batch_size=config.TRENDS_BATCH_SIZE)
        (
            evaluated_map,
            masked_items,
            ind_completed,
            ind_hits,
            ind_calls,
            client,
            hit_rate_limit,
        ) = _evaluate_batches(
            batches,
            cache=cache,
            client=client,
            trendreq_factory=trendreq_factory,
            delay_sec=delay_sec,
            max_retries=max_retries,
            backoff_base_sec=backoff_base_sec,
            min_avg_interest=min_avg_interest,
            masked_sibling_peak=masked_sibling_peak,
            benchmark_keyword=active_benchmark,
        )
        all_evaluated.update(evaluated_map)
        completed_batches += ind_completed
        cache_hits += ind_hits
        network_calls += ind_calls

        if hit_rate_limit:
            break

        if rescue_passes > 0 and masked_items:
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
                    benchmark_keyword=active_benchmark,
                )
                completed_batches += r_completed
                cache_hits += r_hits
                network_calls += r_calls

                for kw, new_rec in rescue_map.items():
                    prev_rec = all_evaluated.get(kw)
                    if (
                        prev_rec is None
                        or new_rec["normalized_interest"] > prev_rec["normalized_interest"]
                    ):
                        if (
                            prev_rec is not None
                            and prev_rec["normalized_interest"] < min_avg_interest
                            and new_rec["normalized_interest"] >= min_avg_interest
                        ):
                            rescued_count += 1
                        new_rec["rescued_from_batch_masking"] = True
                        all_evaluated[kw] = new_rec

                if hit_rate_limit:
                    break
                pending_rescue = next_masked

        if hit_rate_limit:
            break

    payload = _build_output_payload(
        records=list(all_evaluated.values()),
        total_input=len(raw_keywords),
        completed_batches=completed_batches,
        total_batches=total_batches,
        cache_hits=cache_hits,
        network_calls=network_calls,
        partial=hit_rate_limit,
        min_avg_interest=min_avg_interest,
        industry_filter=industry,
        rescued_count=rescued_count,
    )
    _write_json(out_file, payload)
    return payload
