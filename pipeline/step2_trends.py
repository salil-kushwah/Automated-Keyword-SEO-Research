"""Stage 2: Per-industry & anchor-scaled Google Trends demand and 52w trend filter."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pytrends.request import TrendReq

import config
from utils.cache import DiskCache
from utils.storage import atomic_write_json, merge_industry_records
from utils.trends_provider import (
    CsvTrendsProvider,
    PytrendsProvider,
    TrendsProvider,
    TrendsProviderError,
    extract_complete_series_from_df,
    format_pytrends_failure_message,
    is_rate_limit_error,
    is_transient_network_error,
)


class TrendsRateLimitError(RuntimeError):
    """Raised when Google Trends fails after exhausting retries."""


class _TrendReqAdapter:
    """Adapter wrapping a legacy `TrendReq` factory into the `TrendsProvider` protocol."""

    source_name = "google_trends"
    is_local = False

    def __init__(self, factory: Callable[[], TrendReq]) -> None:
        self._factory = factory
        self._client: TrendReq | None = None

    def reset(self) -> None:
        self._client = None

    def fetch_interest_over_time(
        self,
        keywords: list[str],
        timeframe: str,
        geo: str,
    ) -> tuple[dict[str, list[float]], bool]:
        if self._client is None:
            self._client = self._factory()
        self._client.build_payload(kw_list=keywords, timeframe=timeframe, geo=geo)
        df = self._client.interest_over_time()
        return extract_complete_series_from_df(df, keywords)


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


def compute_normalized_interest(
    candidate_avg: float | None,
    benchmark_avg: float | None,
) -> float | None:
    """Scale candidate interest relative to its benchmark (`benchmark=50.0`, uncapped).

    Returns `None` when demand cannot be normalized cleanly (`benchmark_avg <= 0` or missing).
    """
    if candidate_avg is None or benchmark_avg is None or benchmark_avg <= 0:
        return None
    return round((candidate_avg / benchmark_avg) * 50.0, 2)


def prepare_complete_weeks(
    values: list[float],
    complete_weeks_only: bool = True,
) -> list[float]:
    """Trim trailing partial week from legacy 5-year caches lacking `complete_weeks_only`."""
    if not values:
        return []
    if not complete_weeks_only and len(values) > 104:
        return list(values[:-1])
    return list(values)


def analyze_interest_series(
    values: list[float],
    change_threshold: float = config.TREND_SLOPE_CHANGE_THRESHOLD,
    min_nonzero_weeks: int = config.TREND_MIN_NONZERO_WEEKS,
    recent_weeks: int = config.TREND_RECENT_WEEKS,
    prev_weeks: int = config.TREND_PREV_WEEKS,
    complete_weeks_only: bool = True,
) -> dict[str, Any]:
    """Compute 5-year mean interest and 52w-vs-52w trend direction.

    Requires at least `recent_weeks + prev_weeks` (104) complete weeks and at least
    `min_nonzero_weeks` (26) non-zero weeks in that window; otherwise `trend_slope="unknown"`.
    """
    prepared = prepare_complete_weeks(values, complete_weeks_only=complete_weeks_only)
    if not prepared:
        return {
            "avg_interest": None,
            "peak_interest": 0.0,
            "trend_slope_value": 0.0,
            "trend_slope": "unknown",
            "demand_status": "unknown",
        }

    clean = [max(0.0, min(100.0, float(v))) for v in prepared]
    avg = sum(clean) / len(clean)
    peak = max(clean)

    window_size = prev_weeks + recent_weeks
    if len(clean) < window_size:
        return {
            "avg_interest": round(avg, 2),
            "peak_interest": round(peak, 2),
            "trend_slope_value": 0.0,
            "trend_slope": "unknown",
            "demand_status": "measured",
        }

    last_104 = clean[-window_size:]
    nonzero_count = sum(1 for v in last_104 if v > 0)
    if nonzero_count < min_nonzero_weeks:
        return {
            "avg_interest": round(avg, 2),
            "peak_interest": round(peak, 2),
            "trend_slope_value": 0.0,
            "trend_slope": "unknown",
            "demand_status": "measured",
        }

    prev_slice = last_104[:prev_weeks]
    recent_slice = last_104[prev_weeks:]
    prev_mean = sum(prev_slice) / len(prev_slice)
    recent_mean = sum(recent_slice) / len(recent_slice)

    if prev_mean == 0.0:
        if recent_mean > 0.0:
            return {
                "avg_interest": round(avg, 2),
                "peak_interest": round(peak, 2),
                "trend_slope_value": 1.0,
                "trend_slope": "growing",
                "demand_status": "measured",
            }
        return {
            "avg_interest": round(avg, 2),
            "peak_interest": round(peak, 2),
            "trend_slope_value": 0.0,
            "trend_slope": "unknown",
            "demand_status": "measured",
        }

    pct_change = (recent_mean - prev_mean) / prev_mean
    if pct_change >= change_threshold:
        label = "growing"
    elif pct_change <= -change_threshold:
        label = "declining"
    else:
        label = "stable"

    return {
        "avg_interest": round(avg, 2),
        "peak_interest": round(peak, 2),
        "trend_slope_value": round(pct_change, 4),
        "trend_slope": label,
        "demand_status": "measured",
    }


_is_rate_limit_error = is_rate_limit_error
_is_transient_network_error = is_transient_network_error


def default_trendreq_factory() -> TrendReq:
    """Construct TrendReq without retries/backoff_factor to avoid urllib3 v2 crash."""
    return TrendReq(hl=config.TRENDS_HL, tz=config.TRENDS_TZ, timeout=(10, 25))


def _resolve_provider(
    trends_provider: TrendsProvider | None,
    trendreq_factory: Callable[[], TrendReq] | None,
    hl: str = config.TRENDS_HL,
) -> TrendsProvider:
    if trends_provider is not None:
        return trends_provider
    if trendreq_factory is not None:
        return _TrendReqAdapter(trendreq_factory)
    return PytrendsProvider(hl=hl, tz=config.TRENDS_TZ, timeout=(10, 25))


def _read_trends_cache_entry(
    cache: DiskCache,
    cache_key: dict[str, Any],
) -> tuple[dict[str, list[float]] | None, bool]:
    """Read Trends cache entry respecting cache TTL and ignoring empty `[]` payloads.

    Returns `(series_map_or_None, complete_weeks_only)`.
    """
    envelope = cache.get_envelope(cache_key)
    if not isinstance(envelope, dict):
        return None, True
    response = envelope.get("response")
    if not isinstance(response, dict) or "series" not in response:
        return None, True

    series = response["series"]
    if not isinstance(series, dict) or not series or all(not v for v in series.values()):
        # Empty response was cached by older code; treat as cache miss / unknown.
        return None, True

    metadata = envelope.get("metadata") or {}
    complete_only = bool(metadata.get("complete_weeks_only", False))
    return series, complete_only


def fetch_trends_batch(
    batch_keywords: list[str],
    cache: DiskCache,
    trends_provider: TrendsProvider | None = None,
    trendreq_factory: Callable[[], TrendReq] | None = None,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
    benchmark_keyword: str = config.DEFAULT_TRENDS_BENCHMARK,
    timeframe: str = config.TRENDS_TIMEFRAME,
    geo: str = config.TRENDS_GEO,
    hl: str = config.TRENDS_HL,
) -> tuple[dict[str, list[float]], bool, TrendsProvider | None, bool, bool]:
    """Fetch 5-year interest series for up to 4 keywords + benchmark with MD5 caching.

    Returns `(series_map, from_cache, active_provider, is_empty, complete_weeks_only)`.
    Empty responses are NOT written to cache.
    """
    is_local_provider = bool(getattr(trends_provider, "is_local", False))
    cache_key = make_batch_cache_key(
        batch_keywords,
        timeframe=timeframe,
        geo=geo,
        benchmark_keyword=benchmark_keyword,
    )
    if not is_local_provider:
        cached_series, complete_only = _read_trends_cache_entry(cache, cache_key)
        if cached_series is not None:
            return cached_series, True, trends_provider, False, complete_only

    kw_list = (
        list(dict.fromkeys([*batch_keywords, benchmark_keyword]))
        if benchmark_keyword
        else list(batch_keywords)
    )
    provider = _resolve_provider(trends_provider, trendreq_factory, hl=hl)
    is_local_provider = bool(getattr(provider, "is_local", False))
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        if delay_sec > 0 and not is_local_provider:
            time.sleep(delay_sec)
        try:
            series_map, is_empty = provider.fetch_interest_over_time(
                keywords=kw_list,
                timeframe=timeframe,
                geo=geo,
            )
            if is_empty or not series_map or all(not v for v in series_map.values()):
                return {kw: [] for kw in kw_list}, False, provider, True, True

            if not is_local_provider:
                cache.set(
                    cache_key,
                    {"series": series_map, "benchmark_keyword": benchmark_keyword},
                    metadata={
                        "timeframe": timeframe,
                        "geo": geo,
                        "benchmark_keyword": benchmark_keyword,
                        "complete_weeks_only": True,
                    },
                )
            return series_map, False, provider, False, True
        except TrendsProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - handle pytrends/requests 429 & timeouts
            last_exc = exc
            is_rl = is_rate_limit_error(exc)
            is_net = is_transient_network_error(exc)
            if not (is_rl or is_net):
                raise TrendsProviderError(format_pytrends_failure_message(exc)) from exc
            if attempt >= max_retries:
                raise TrendsRateLimitError(
                    f"Google Trends request failed after {max_retries} retries: {exc}"
                ) from exc
            time.sleep(backoff_base_sec * (2**attempt))
            if is_net and hasattr(provider, "reset"):
                provider.reset()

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


def _measure_pair_ratio(
    term: str,
    ref_term: str,
    *,
    cache: DiskCache,
    min_reliable_avg: float,
    provider: TrendsProvider | None,
    trendreq_factory: Callable[[], TrendReq] | None,
    delay_sec: float,
    max_retries: int,
    backoff_base_sec: float,
    geo: str = config.TRENDS_GEO,
    hl: str = config.TRENDS_HL,
) -> tuple[float | None, float, float, bool, TrendsProvider | None]:
    """Compare `[term]` vs `ref_term` pairwise; return ratio only if both avg >= `min_reliable_avg`."""
    series_map, from_cache, provider, is_empty, complete_only = fetch_trends_batch(
        batch_keywords=[term],
        cache=cache,
        trends_provider=provider,
        trendreq_factory=trendreq_factory,
        delay_sec=delay_sec,
        max_retries=max_retries,
        backoff_base_sec=backoff_base_sec,
        benchmark_keyword=ref_term,
        geo=geo,
        hl=hl,
    )
    if is_empty:
        return None, 0.0, 0.0, from_cache, provider

    term_avg = analyze_interest_series(
        series_map.get(term, []), complete_weeks_only=complete_only
    )["avg_interest"]
    ref_avg = analyze_interest_series(
        series_map.get(ref_term, []), complete_weeks_only=complete_only
    )["avg_interest"]

    if term_avg is None or ref_avg is None or term_avg < min_reliable_avg or ref_avg < min_reliable_avg or ref_avg <= 0:
        return None, float(term_avg or 0.0), float(ref_avg or 0.0), from_cache, provider
    return round(term_avg / ref_avg, 6), term_avg, ref_avg, from_cache, provider


def compute_industry_anchor_scales(
    industries: list[str],
    cache: DiskCache,
    *,
    global_anchor: str = config.TRENDS_GLOBAL_ANCHOR,
    min_reliable_avg: float = config.TRENDS_MIN_RELIABLE_ANCHOR_AVG,
    bridge_terms: list[str] | None = None,
    trends_provider: TrendsProvider | None = None,
    trendreq_factory: Callable[[], TrendReq] | None = None,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
    trusted_vs_anchor_out: dict[str, float] | None = None,
    geo: str = config.TRENDS_GEO,
    hl: str = config.TRENDS_HL,
) -> tuple[dict[str, float | None], int, int, TrendsProvider | None, bool]:
    """Compute multiplier per industry scaling its benchmark against `global_anchor`.

    Refuses direct ratios whenever either term averages below `min_reliable_avg` (10.0),
    bridging through mid-sized terms whose hops each satisfy `min_avg >= min_reliable_avg`.
    Returns `(scales, cache_hits, network_calls, provider, hit_rate_limit)`.
    """
    scales: dict[str, float | None] = {}
    bench_to_industries: dict[str, list[str]] = defaultdict(list)
    for ind in industries:
        bench = config.get_industry_benchmark(ind)
        if bench == global_anchor:
            scales[ind] = 1.0
        else:
            bench_to_industries[bench].append(ind)

    unique_benchmarks = list(bench_to_industries.keys())
    if not unique_benchmarks:
        if trusted_vs_anchor_out is not None:
            trusted_vs_anchor_out[global_anchor] = 1.0
        return scales, 0, 0, trends_provider, False

    hits = 0
    calls = 0
    provider = trends_provider
    hit_rate_limit = False
    trusted_vs_anchor: dict[str, float] = {global_anchor: 1.0}
    unresolved: dict[str, tuple[float, float]] = {}

    for bench in unique_benchmarks:
        try:
            ratio, b_avg, a_avg, from_cache, provider = _measure_pair_ratio(
                bench,
                global_anchor,
                cache=cache,
                min_reliable_avg=min_reliable_avg,
                provider=provider,
                trendreq_factory=trendreq_factory,
                delay_sec=delay_sec,
                max_retries=max_retries,
                backoff_base_sec=backoff_base_sec,
                geo=geo,
                hl=hl,
            )
        except TrendsRateLimitError:
            hit_rate_limit = True
            for rem in unique_benchmarks:
                if rem not in trusted_vs_anchor:
                    for ind in bench_to_industries[rem]:
                        scales[ind] = None
            if trusted_vs_anchor_out is not None:
                trusted_vs_anchor_out.update(trusted_vs_anchor)
            return scales, hits, calls, provider, hit_rate_limit

        hits += 1 if from_cache else 0
        calls += 0 if from_cache else 1
        if ratio is not None:
            trusted_vs_anchor[bench] = ratio
            for ind in bench_to_industries[bench]:
                scales[ind] = ratio
        else:
            unresolved[bench] = (b_avg, a_avg)

    if unresolved:
        pending = dict(unresolved)

        def _try_bridge_for_pending(bridge: str) -> None:
            nonlocal hits, calls, provider, hit_rate_limit
            scale_bridge = trusted_vs_anchor.get(bridge)
            if scale_bridge is None:
                return
            solved: list[str] = []
            for bench in list(pending):
                try:
                    ratio_vs_bridge, _, _, from_cache, provider = _measure_pair_ratio(
                        bench,
                        bridge,
                        cache=cache,
                        min_reliable_avg=min_reliable_avg,
                        provider=provider,
                        trendreq_factory=trendreq_factory,
                        delay_sec=delay_sec,
                        max_retries=max_retries,
                        backoff_base_sec=backoff_base_sec,
                        geo=geo,
                        hl=hl,
                    )
                except TrendsRateLimitError:
                    hit_rate_limit = True
                    break
                hits += 1 if from_cache else 0
                calls += 0 if from_cache else 1
                if ratio_vs_bridge is not None:
                    full_scale = round(ratio_vs_bridge * scale_bridge, 6)
                    trusted_vs_anchor[bench] = full_scale
                    for ind in bench_to_industries[bench]:
                        scales[ind] = full_scale
                    solved.append(bench)
            for bench in solved:
                pending.pop(bench, None)

        # Pass 1: try already-trusted industry benchmarks (zero extra calibration calls).
        existing_bridges = sorted(
            (b for b in trusted_vs_anchor if b != global_anchor),
            key=lambda b: abs(trusted_vs_anchor[b] - 1.0),
        )
        for bridge in existing_bridges:
            if not pending or hit_rate_limit:
                break
            _try_bridge_for_pending(bridge)

        # Pass 2: lazily calibrate configured mid-sized bridges one at a time only if still needed.
        extra_bridges = list(
            bridge_terms if bridge_terms is not None else config.TRENDS_ANCHOR_BRIDGE_TERMS
        )
        for bridge in extra_bridges:
            if not pending or hit_rate_limit:
                break
            if bridge in trusted_vs_anchor:
                continue
            try:
                ratio, _, _, from_cache, provider = _measure_pair_ratio(
                    bridge,
                    global_anchor,
                    cache=cache,
                    min_reliable_avg=min_reliable_avg,
                    provider=provider,
                    trendreq_factory=trendreq_factory,
                    delay_sec=delay_sec,
                    max_retries=max_retries,
                    backoff_base_sec=backoff_base_sec,
                    geo=geo,
                    hl=hl,
                )
            except TrendsRateLimitError:
                hit_rate_limit = True
                break
            hits += 1 if from_cache else 0
            calls += 0 if from_cache else 1
            if ratio is not None:
                trusted_vs_anchor[bridge] = ratio
                _try_bridge_for_pending(bridge)

        # Pass 3: try newly solved benchmarks for any chained 2-hop small/large terms.
        for bridge in [b for b in list(trusted_vs_anchor) if b not in existing_bridges and b != global_anchor]:
            if not pending or hit_rate_limit:
                break
            _try_bridge_for_pending(bridge)

        for bench in pending:
            for ind in bench_to_industries[bench]:
                scales[ind] = None

    if trusted_vs_anchor_out is not None:
        trusted_vs_anchor_out.update(trusted_vs_anchor)
    return scales, hits, calls, provider, hit_rate_limit


def _apply_anchor_scale(
    normalized_interest: float | None,
    scale: float | None,
) -> float | None:
    if normalized_interest is None or scale is None:
        return None
    return round(normalized_interest * scale, 2)


def _resolve_via_bridge(
    kw: str,
    *,
    cache: DiskCache,
    provider: TrendsProvider | None,
    trendreq_factory: Callable[[], TrendReq] | None,
    delay_sec: float,
    max_retries: int,
    backoff_base_sec: float,
    benchmark_keyword: str,
    anchor_scale: float | None,
    global_anchor: str,
    min_reliable_avg: float,
    trusted_vs_anchor: dict[str, float],
    failed_bridges: set[str],
    bridge_terms: list[str],
    geo: str = config.TRENDS_GEO,
    hl: str = config.TRENDS_HL,
) -> tuple[
    dict[str, Any] | None,
    float | None,
    float | None,
    str | None,
    float | None,
    int,
    int,
    TrendsProvider | None,
]:
    """Retry `kw` against reliable bridge terms calibrated to `global_anchor`."""
    hits = 0
    calls = 0
    active_provider = provider
    candidates = [
        b
        for b in dict.fromkeys([global_anchor, *trusted_vs_anchor.keys(), *bridge_terms])
        if b and b != kw and b != benchmark_keyword
    ]

    for bridge in candidates:
        if bridge in failed_bridges:
            continue
        scale_b = trusted_vs_anchor.get(bridge)
        if scale_b is None:
            if bridge == global_anchor:
                scale_b = 1.0
                trusted_vs_anchor[bridge] = 1.0
            else:
                ratio, _, _, cal_cached, active_provider = _measure_pair_ratio(
                    bridge,
                    global_anchor,
                    cache=cache,
                    min_reliable_avg=min_reliable_avg,
                    provider=active_provider,
                    trendreq_factory=trendreq_factory,
                    delay_sec=delay_sec,
                    max_retries=max_retries,
                    backoff_base_sec=backoff_base_sec,
                    geo=geo,
                    hl=hl,
                )
                hits += 1 if cal_cached else 0
                calls += 0 if cal_cached else 1
                if ratio is None:
                    failed_bridges.add(bridge)
                    continue
                trusted_vs_anchor[bridge] = ratio
                scale_b = ratio

        b_series, b_cached, active_provider, b_empty, b_complete = fetch_trends_batch(
            batch_keywords=[kw],
            cache=cache,
            trends_provider=active_provider,
            trendreq_factory=trendreq_factory,
            delay_sec=delay_sec,
            max_retries=max_retries,
            backoff_base_sec=backoff_base_sec,
            benchmark_keyword=bridge,
            geo=geo,
            hl=hl,
        )
        hits += 1 if b_cached else 0
        calls += 0 if b_cached else 1
        if b_empty:
            continue

        b_cand_metrics = analyze_interest_series(
            b_series.get(kw, []), complete_weeks_only=b_complete
        )
        b_ref_metrics = analyze_interest_series(
            b_series.get(bridge, []), complete_weeks_only=b_complete
        )
        b_cand_avg = b_cand_metrics["avg_interest"]
        b_ref_avg = b_ref_metrics["avg_interest"]
        if (
            b_cand_avg is None
            or b_cand_avg <= 0
            or b_ref_avg is None
            or b_ref_avg < min_reliable_avg
        ):
            continue

        cross_val = round((b_cand_avg / b_ref_avg) * 50.0 * scale_b, 2)
        norm_val = (
            round(cross_val / anchor_scale, 2)
            if (anchor_scale is not None and anchor_scale > 0)
            else cross_val
        )
        return (
            b_cand_metrics,
            norm_val,
            cross_val,
            bridge,
            b_ref_avg,
            hits,
            calls,
            active_provider,
        )

    return None, None, None, None, None, hits, calls, active_provider


def _evaluate_batches(
    batches: list[list[dict[str, Any]]],
    *,
    cache: DiskCache,
    provider: TrendsProvider | None,
    trendreq_factory: Callable[[], TrendReq] | None,
    delay_sec: float,
    max_retries: int,
    backoff_base_sec: float,
    min_avg_interest: float,
    masked_sibling_peak: float,
    benchmark_keyword: str,
    anchor_scale: float | None,
    min_reliable_benchmark_avg: float = config.TRENDS_MIN_RELIABLE_BENCHMARK_AVG,
    global_anchor: str = config.TRENDS_GLOBAL_ANCHOR,
    bridge_terms: list[str] | None = None,
    trusted_vs_anchor: dict[str, float] | None = None,
    failed_bridges: set[str] | None = None,
    geo: str = config.TRENDS_GEO,
    hl: str = config.TRENDS_HL,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int, int, int, TrendsProvider | None, bool]:
    """Evaluate benchmarked batches, retrying unreliable benchmarks solo then via bridge terms."""
    evaluated_map: dict[str, dict[str, Any]] = {}
    masked_items: list[dict[str, Any]] = []
    completed = 0
    cache_hits = 0
    network_calls = 0
    active_provider = provider
    active_trusted = trusted_vs_anchor if trusted_vs_anchor is not None else {global_anchor: 1.0}
    active_failed = failed_bridges if failed_bridges is not None else set()
    active_bridges = list(
        bridge_terms if bridge_terms is not None else config.TRENDS_ANCHOR_BRIDGE_TERMS
    )

    for batch in batches:
        batch_kws = [item["keyword"] for item in batch]
        try:
            series_map, from_cache, active_provider, is_empty, complete_only = fetch_trends_batch(
                batch_keywords=batch_kws,
                cache=cache,
                trends_provider=active_provider,
                trendreq_factory=trendreq_factory,
                delay_sec=delay_sec,
                max_retries=max_retries,
                backoff_base_sec=backoff_base_sec,
                benchmark_keyword=benchmark_keyword,
                geo=geo,
                hl=hl,
            )
        except TrendsRateLimitError:
            return (
                evaluated_map,
                masked_items,
                completed,
                cache_hits,
                network_calls,
                active_provider,
                True,
            )

        if from_cache:
            cache_hits += 1
        else:
            network_calls += 1
        completed += 1

        if is_empty:
            for item in batch:
                kw = item["keyword"]
                evaluated_map[kw] = {
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "keyword": kw,
                    "industry": item.get("industry", "general"),
                    "seed": item.get("seed", ""),
                    "modifier": item.get("modifier", ""),
                    "source_queries": item.get("source_queries", []),
                    "avg_interest": None,
                    "peak_interest": 0.0,
                    "trend_slope_value": 0.0,
                    "trend_slope": "unknown",
                    "demand_status": "unknown",
                    "demand_source": "unknown",
                    "normalized_interest": None,
                    "cross_industry_interest": None,
                    "benchmark_keyword": benchmark_keyword,
                    "benchmark_avg_interest": None,
                }
            continue

        benchmark_metrics = analyze_interest_series(
            series_map.get(benchmark_keyword, []), complete_weeks_only=complete_only
        )
        benchmark_avg = benchmark_metrics["avg_interest"]

        batch_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
        max_candidate_peak = 0.0
        for item in batch:
            kw = item["keyword"]
            metrics = analyze_interest_series(
                series_map.get(kw, []), complete_weeks_only=complete_only
            )
            cand_avg = metrics["avg_interest"]
            eff_bench_avg = benchmark_avg
            used_bridge: str | None = None
            resolved_via_bridge = False
            norm_interest: float | None
            cross_interest: float | None

            if (
                cand_avg is not None
                and cand_avg > 0
                and (eff_bench_avg is None or eff_bench_avg < min_reliable_benchmark_avg)
            ):
                # 1) Retry keyword alone with the benchmark (when batch had >1 candidate).
                if len(batch) > 1:
                    try:
                        pair_series, p_cached, active_provider, p_empty, p_complete = fetch_trends_batch(
                            batch_keywords=[kw],
                            cache=cache,
                            trends_provider=active_provider,
                            trendreq_factory=trendreq_factory,
                            delay_sec=delay_sec,
                            max_retries=max_retries,
                            backoff_base_sec=backoff_base_sec,
                            benchmark_keyword=benchmark_keyword,
                            geo=geo,
                            hl=hl,
                        )
                        cache_hits += 1 if p_cached else 0
                        network_calls += 0 if p_cached else 1
                    except TrendsRateLimitError:
                        return (
                            evaluated_map,
                            masked_items,
                            completed,
                            cache_hits,
                            network_calls,
                            active_provider,
                            True,
                        )

                    if p_empty:
                        cand_avg = None
                        eff_bench_avg = None
                    else:
                        metrics = analyze_interest_series(
                            pair_series.get(kw, []), complete_weeks_only=p_complete
                        )
                        cand_avg = metrics["avg_interest"]
                        eff_bench_avg = analyze_interest_series(
                            pair_series.get(benchmark_keyword, []), complete_weeks_only=p_complete
                        )["avg_interest"]

                # 2) If benchmark is still below reliable minimum, try a bridge term.
                if eff_bench_avg is None or eff_bench_avg < min_reliable_benchmark_avg:
                    if cand_avg == 0.0 and eff_bench_avg is not None and eff_bench_avg >= min_reliable_benchmark_avg:
                        pass
                    else:
                        try:
                            (
                                b_metrics,
                                b_norm,
                                b_cross,
                                b_name,
                                b_ref_avg,
                                b_hits,
                                b_calls,
                                active_provider,
                            ) = _resolve_via_bridge(
                                kw,
                                cache=cache,
                                provider=active_provider,
                                trendreq_factory=trendreq_factory,
                                delay_sec=delay_sec,
                                max_retries=max_retries,
                                backoff_base_sec=backoff_base_sec,
                                benchmark_keyword=benchmark_keyword,
                                anchor_scale=anchor_scale,
                                global_anchor=global_anchor,
                                min_reliable_avg=min_reliable_benchmark_avg,
                                trusted_vs_anchor=active_trusted,
                                failed_bridges=active_failed,
                                bridge_terms=active_bridges,
                                geo=geo,
                                hl=hl,
                            )
                            cache_hits += b_hits
                            network_calls += b_calls
                        except TrendsRateLimitError:
                            return (
                                evaluated_map,
                                masked_items,
                                completed,
                                cache_hits,
                                network_calls,
                                active_provider,
                                True,
                            )

                        if b_metrics is not None:
                            metrics = b_metrics
                            cand_avg = metrics["avg_interest"]
                            eff_bench_avg = b_ref_avg
                            norm_interest = b_norm
                            cross_interest = b_cross
                            used_bridge = b_name
                            resolved_via_bridge = True
                        else:
                            metrics = {
                                "avg_interest": None,
                                "peak_interest": 0.0,
                                "trend_slope_value": 0.0,
                                "trend_slope": "unknown",
                                "demand_status": "unknown",
                            }
                            cand_avg = None
                            norm_interest = None
                            cross_interest = None

            if not resolved_via_bridge:
                if cand_avg is None or metrics.get("demand_status") == "unknown":
                    norm_interest = None
                    cross_interest = None
                elif cand_avg == 0.0:
                    norm_interest = 0.0
                    cross_interest = _apply_anchor_scale(norm_interest, anchor_scale)
                elif eff_bench_avg is None or eff_bench_avg < min_reliable_benchmark_avg:
                    norm_interest = None
                    cross_interest = None
                    metrics["demand_status"] = "unknown"
                else:
                    norm_interest = compute_normalized_interest(cand_avg, eff_bench_avg)
                    if norm_interest is None:
                        metrics["demand_status"] = "unknown"
                    cross_interest = _apply_anchor_scale(norm_interest, anchor_scale)

            max_candidate_peak = max(max_candidate_peak, metrics["peak_interest"])
            source_label = (
                "unknown"
                if metrics.get("demand_status") == "unknown"
                else str(getattr(active_provider, "source_name", "google_trends"))
            )
            record = {
                "schema_version": config.DATA_SCHEMA_VERSION,
                "keyword": kw,
                "industry": item.get("industry", "general"),
                "seed": item.get("seed", ""),
                "modifier": item.get("modifier", ""),
                "source_queries": item.get("source_queries", []),
                **metrics,
                "demand_source": source_label,
                "normalized_interest": norm_interest,
                "cross_industry_interest": cross_interest,
                "benchmark_keyword": benchmark_keyword,
                "benchmark_avg_interest": eff_bench_avg,
            }
            if used_bridge is not None:
                record["demand_bridge_keyword"] = used_bridge
            evaluated_map[kw] = record
            batch_records.append((item, record))

        if max_candidate_peak >= masked_sibling_peak:
            for item, record in batch_records:
                norm_val = record["normalized_interest"]
                if (
                    norm_val is not None
                    and norm_val < min_avg_interest
                    and record["peak_interest"] < masked_sibling_peak
                ):
                    masked_items.append(item)

    return (
        evaluated_map,
        masked_items,
        completed,
        cache_hits,
        network_calls,
        active_provider,
        False,
    )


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
    anchor_scales: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Build and sort the Stage 2 JSON output payload (preserving unknown demand rows)."""
    trend_rank = {"growing": 3, "stable": 2, "unknown": 1, "declining": 0}
    surviving = [
        rec
        for rec in records
        if rec.get("normalized_interest") is None
        or float(rec["normalized_interest"]) >= min_avg_interest
    ]
    surviving.sort(
        key=lambda r: (
            1 if r.get("normalized_interest") is not None else 0,
            float(r.get("cross_industry_interest") or r.get("normalized_interest") or 0.0),
            float(r.get("normalized_interest") or 0.0),
            trend_rank.get(r.get("trend_slope", "unknown"), 0),
        ),
        reverse=True,
    )
    by_industry: dict[str, int] = defaultdict(int)
    for rec in surviving:
        by_industry[str(rec.get("industry") or "general")] += 1

    return {
        "schema_version": config.DATA_SCHEMA_VERSION,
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
        "anchor_keyword": config.TRENDS_GLOBAL_ANCHOR,
        "anchor_scales": anchor_scales or {},
        "industries_summary": dict(sorted(by_industry.items())),
        "candidates": surviving,
    }


def run_trends_filter(
    input_path: Path | None = None,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    industry: str = "all",
    min_avg_interest: float = config.MIN_AVG_INTEREST,
    trends_provider: TrendsProvider | None = None,
    trendreq_factory: Callable[[], TrendReq] | None = None,
    delay_sec: float = config.TRENDS_DELAY_SEC,
    max_retries: int = config.TRENDS_MAX_RETRIES,
    backoff_base_sec: float = config.TRENDS_BACKOFF_BASE_SEC,
    rescue_passes: int = config.TRENDS_RESCUE_PASSES,
    masked_sibling_peak: float = config.TRENDS_MASKED_SIBLING_PEAK,
    benchmark_keyword: str | None = None,
    global_anchor: str = config.TRENDS_GLOBAL_ANCHOR,
    min_reliable_benchmark_avg: float = config.TRENDS_MIN_RELIABLE_BENCHMARK_AVG,
    bridge_terms: list[str] | None = None,
    geo: str = config.TRENDS_GEO,
    hl: str = config.TRENDS_HL,
    trends_csv: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 2 per-industry & anchor-scaled Google Trends filtering."""
    in_file = Path(input_path or config.RAW_KEYWORDS_PATH)
    out_file = Path(output_path or config.TREND_FILTERED_PATH)
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="trends")

    raw_keywords = load_raw_keywords(in_file, industry=industry)
    grouped = group_keywords_by_industry(raw_keywords)

    provider = trends_provider
    if provider is None and trends_csv is not None:
        provider = CsvTrendsProvider.from_csv(Path(trends_csv))
    trusted_vs_anchor: dict[str, float] = {global_anchor: 1.0}
    failed_bridges: set[str] = set()
    anchor_scales, a_hits, a_calls, provider, hit_rate_limit = compute_industry_anchor_scales(
        list(grouped.keys()),
        cache=cache,
        global_anchor=global_anchor,
        bridge_terms=bridge_terms,
        trends_provider=provider,
        trendreq_factory=trendreq_factory,
        delay_sec=delay_sec,
        max_retries=max_retries,
        backoff_base_sec=backoff_base_sec,
        trusted_vs_anchor_out=trusted_vs_anchor,
        geo=geo,
        hl=hl,
    )

    all_evaluated: dict[str, dict[str, Any]] = {}
    completed_batches = 0
    total_batches = sum(
        len(chunk_keywords(items, batch_size=config.TRENDS_BATCH_SIZE))
        for items in grouped.values()
    )
    cache_hits = a_hits
    network_calls = a_calls
    rescued_count = 0

    for industry_key, group_items in grouped.items():
        if hit_rate_limit:
            break
        active_benchmark = (
            benchmark_keyword
            if benchmark_keyword is not None
            else config.get_industry_benchmark(industry_key)
        )
        scale = 1.0 if benchmark_keyword is not None else anchor_scales.get(industry_key, 1.0)
        batches = chunk_keywords(group_items, batch_size=config.TRENDS_BATCH_SIZE)
        (
            evaluated_map,
            masked_items,
            ind_completed,
            ind_hits,
            ind_calls,
            provider,
            ind_rate_limit,
        ) = _evaluate_batches(
            batches,
            cache=cache,
            provider=provider,
            trendreq_factory=trendreq_factory,
            delay_sec=delay_sec,
            max_retries=max_retries,
            backoff_base_sec=backoff_base_sec,
            min_avg_interest=min_avg_interest,
            masked_sibling_peak=masked_sibling_peak,
            benchmark_keyword=active_benchmark,
            anchor_scale=scale,
            min_reliable_benchmark_avg=min_reliable_benchmark_avg,
            global_anchor=global_anchor,
            bridge_terms=bridge_terms,
            trusted_vs_anchor=trusted_vs_anchor,
            failed_bridges=failed_bridges,
            geo=geo,
            hl=hl,
        )
        all_evaluated.update(evaluated_map)
        completed_batches += ind_completed
        cache_hits += ind_hits
        network_calls += ind_calls
        hit_rate_limit = hit_rate_limit or ind_rate_limit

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
                    provider,
                    r_rate_limit,
                ) = _evaluate_batches(
                    rescue_batches,
                    cache=cache,
                    provider=provider,
                    trendreq_factory=trendreq_factory,
                    delay_sec=delay_sec,
                    max_retries=max_retries,
                    backoff_base_sec=backoff_base_sec,
                    min_avg_interest=min_avg_interest,
                    masked_sibling_peak=masked_sibling_peak,
                    benchmark_keyword=active_benchmark,
                    anchor_scale=scale,
                    min_reliable_benchmark_avg=min_reliable_benchmark_avg,
                    global_anchor=global_anchor,
                    bridge_terms=bridge_terms,
                    trusted_vs_anchor=trusted_vs_anchor,
                    failed_bridges=failed_bridges,
                    geo=geo,
                    hl=hl,
                )
                completed_batches += r_completed
                cache_hits += r_hits
                network_calls += r_calls
                hit_rate_limit = hit_rate_limit or r_rate_limit

                for kw, new_rec in rescue_map.items():
                    prev_rec = all_evaluated.get(kw)
                    prev_norm = prev_rec.get("normalized_interest") if prev_rec else None
                    new_norm = new_rec.get("normalized_interest")
                    if prev_rec is None or (
                        new_norm is not None and (prev_norm is None or new_norm > prev_norm)
                    ):
                        if (
                            prev_rec is not None
                            and (prev_norm is None or prev_norm < min_avg_interest)
                            and (new_norm is not None and new_norm >= min_avg_interest)
                        ):
                            rescued_count += 1
                        new_rec["rescued_from_batch_masking"] = True
                        all_evaluated[kw] = new_rec

                if hit_rate_limit:
                    break
                pending_rescue = next_masked

        if hit_rate_limit:
            break

    merged_surviving = merge_industry_records(
        out_file,
        list_key="candidates",
        new_records=[
            rec
            for rec in all_evaluated.values()
            if rec.get("normalized_interest") is None
            or float(rec["normalized_interest"]) >= min_avg_interest
        ],
        industry=industry,
        partial=hit_rate_limit,
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    payload = _build_output_payload(
        records=merged_surviving,
        total_input=len(raw_keywords),
        completed_batches=completed_batches,
        total_batches=total_batches,
        cache_hits=cache_hits,
        network_calls=network_calls,
        partial=hit_rate_limit,
        min_avg_interest=min_avg_interest,
        industry_filter=industry,
        rescued_count=rescued_count,
        anchor_scales=anchor_scales,
    )
    payload["geo"] = geo
    payload["hl"] = hl
    payload["trends_provider"] = str(getattr(provider, "source_name", "google_trends"))
    if trends_csv is not None:
        payload["trends_csv"] = str(trends_csv)
    atomic_write_json(out_file, payload)
    return payload
