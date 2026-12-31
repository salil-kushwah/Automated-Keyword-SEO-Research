"""Google Keyword Planner CSV/TSV export importer for measured monthly searches and CPC."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from utils.storage import atomic_write_json

_MULTIPLIERS: dict[str, float] = {
    "k": 1_000.0,
    "m": 1_000_000.0,
    "b": 1_000_000_000.0,
}
_SHORTHAND_NUM_RE = re.compile(r"^\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kmb])?\s*$", re.IGNORECASE)
_RANGE_SEP_RE = re.compile(r"\s*[-–—]\s*")
_CURRENCY_NUM_RE = re.compile(r"(-?[0-9][0-9,]*(?:\.[0-9]+)?)")

_KEYWORD_HEADERS = {"keyword", "keywords", "search term", "search_term"}
_VOLUME_HEADERS = {
    "avg. monthly searches",
    "avg monthly searches",
    "monthly searches",
    "monthly_searches",
    "search volume",
    "volume",
}
_CPC_HEADERS = {"cpc", "avg. cpc", "avg cpc"}
_CPC_LOW_HEADERS = {"top of page bid (low range)", "low top of page bid", "cpc_low"}
_CPC_HIGH_HEADERS = {"top of page bid (high range)", "high top of page bid", "cpc_high"}
_CURRENCY_HEADERS = {"currency"}
_COMP_HEADERS = {"competition", "competition (indexed value)"}
_FREE_TIER_BUCKET_BOUNDS: dict[int, tuple[int, int]] = {
    5: (0, 10),
    50: (10, 100),
    500: (100, 1_000),
    5_000: (1_000, 10_000),
    50_000: (10_000, 100_000),
    500_000: (100_000, 1_000_000),
    5_000_000: (1_000_000, 10_000_000),
}


def _decode_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252"):
        try:
            text = raw.decode(encoding)
            if "\x00" not in text:
                return text
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_shorthand_number(token: str) -> float | None:
    match = _SHORTHAND_NUM_RE.match(token)
    if not match:
        return None
    base = float(match.group(1).replace(",", ""))
    suffix = (match.group(2) or "").lower()
    return base * _MULTIPLIERS.get(suffix, 1.0)


def parse_monthly_searches(
    raw: Any,
) -> tuple[int | None, int | None, int | None, bool]:
    """Parse exact counts (`1200`) or GKP ranges (`1K - 10K`, `< 10`).

    Returns `(midpoint_or_exact, range_min, range_max, is_range)`.
    """
    if raw is None:
        return None, None, None, False
    text = str(raw).strip()
    if not text or text in {"--", "-", "n/a", "N/A", "unknown"}:
        return None, None, None, False

    if text.startswith("<"):
        hi = _parse_shorthand_number(text[1:].strip())
        if hi is None:
            return None, None, None, False
        hi_int = int(round(hi))
        return max(0, hi_int // 2), 0, hi_int, True

    parts = _RANGE_SEP_RE.split(text)
    if len(parts) == 2 and parts[0] and parts[1]:
        lo = _parse_shorthand_number(parts[0])
        hi = _parse_shorthand_number(parts[1])
        if lo is not None and hi is not None:
            lo_int = int(round(min(lo, hi)))
            hi_int = int(round(max(lo, hi)))
            mid = int(round((lo_int + hi_int) / 2.0))
            return mid, lo_int, hi_int, True

    exact = _parse_shorthand_number(text)
    if exact is not None:
        val = int(round(exact))
        return val, val, val, False
    return None, None, None, False


def parse_cpc_value(raw: Any) -> float | None:
    """Parse numeric CPC or bid string (e.g. `$2.45`, `US$1,200.50`) into a float."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"--", "-", "n/a", "N/A", "unknown"}:
        return None
    match = _CURRENCY_NUM_RE.search(text)
    if not match:
        return None
    val = float(match.group(1).replace(",", ""))
    if val < 0:
        return None
    return round(val, 2)


def _find_header_and_delimiter(lines: list[str]) -> tuple[int, str]:
    """Locate the column header line (skipping GKP title/date banner rows) and delimiter."""
    for idx, line in enumerate(lines[:10]):
        stripped = line.strip()
        if not stripped:
            continue
        for delim in ("\t", ",", ";"):
            cols = [c.strip().strip('"').lower() for c in next(csv.reader([line], delimiter=delim))]
            if any(c in _KEYWORD_HEADERS for c in cols) and len(cols) >= 2:
                return idx, delim
    raise ValueError(
        "Could not locate a 'Keyword' header row in Google Keyword Planner CSV export."
    )


def parse_gkp_csv(csv_path: Path) -> dict[str, dict[str, Any]]:
    """Parse a Google Keyword Planner CSV/TSV file into a normalized keyword lookup dict."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Google Keyword Planner CSV not found: {path}")

    text = _decode_text_file(path)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {}

    header_idx, delimiter = _find_header_and_delimiter(lines)
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])), delimiter=delimiter)
    if not reader.fieldnames:
        return {}

    norm_to_orig: dict[str, str] = {}
    for col in reader.fieldnames:
        if col is not None:
            norm_to_orig[col.strip().lower()] = col

    def _pick_col(candidates: set[str]) -> str | None:
        for cand in candidates:
            if cand in norm_to_orig:
                return norm_to_orig[cand]
        return None

    kw_col = _pick_col(_KEYWORD_HEADERS)
    vol_col = _pick_col(_VOLUME_HEADERS)
    cpc_col = _pick_col(_CPC_HEADERS)
    low_col = _pick_col(_CPC_LOW_HEADERS)
    high_col = _pick_col(_CPC_HIGH_HEADERS)
    curr_col = _pick_col(_CURRENCY_HEADERS)
    comp_col = _pick_col(_COMP_HEADERS)
    month_cols = [
        col for col in reader.fieldnames if col is not None and col.strip().lower().startswith("searches:")
    ]

    if kw_col is None:
        raise ValueError("Keyword column missing from Google Keyword Planner CSV.")

    parsed: dict[str, dict[str, Any]] = {}
    for row in reader:
        raw_kw = str(row.get(kw_col) or "").strip().lower()
        if not raw_kw:
            continue

        vol, vol_min, vol_max, is_range = parse_monthly_searches(
            row.get(vol_col) if vol_col else None
        )
        # Free Google Ads accounts export range midpoints (50, 500, 5000, 50000...)
        # while leaving every `Searches: <Month>` column blank.
        if (
            vol is not None
            and not is_range
            and month_cols
            and all(not str(row.get(mc) or "").strip() for mc in month_cols)
            and vol in _FREE_TIER_BUCKET_BOUNDS
        ):
            is_range = True
            vol_min, vol_max = _FREE_TIER_BUCKET_BOUNDS[vol]
        direct_cpc = parse_cpc_value(row.get(cpc_col) if cpc_col else None)
        cpc_low = parse_cpc_value(row.get(low_col) if low_col else None)
        cpc_high = parse_cpc_value(row.get(high_col) if high_col else None)

        if direct_cpc is not None:
            cpc = direct_cpc
        elif cpc_low is not None and cpc_high is not None:
            cpc = round((cpc_low + cpc_high) / 2.0, 2)
        elif cpc_low is not None:
            cpc = cpc_low
        elif cpc_high is not None:
            cpc = cpc_high
        else:
            cpc = None

        currency = str(row.get(curr_col) or "").strip() if curr_col else ""
        gkp_comp = str(row.get(comp_col) or "").strip() if comp_col else ""

        entry = {
            "keyword": raw_kw,
            "monthly_searches": vol,
            "monthly_searches_min": vol_min,
            "monthly_searches_max": vol_max,
            "monthly_searches_is_range": is_range,
            "cpc": cpc,
            "cpc_low": cpc_low,
            "cpc_high": cpc_high,
            "currency": currency,
            "gkp_competition": gkp_comp,
        }
        existing = parsed.get(raw_kw)
        if existing is None or (
            (entry["monthly_searches"] or -1) > (existing["monthly_searches"] or -1)
            or (existing["cpc"] is None and entry["cpc"] is not None)
        ):
            parsed[raw_kw] = entry

    return parsed


def import_gkp_csv(
    csv_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Import a Google Keyword Planner CSV export and persist it as normalized JSON."""
    out_file = Path(output_path or config.GKP_IMPORTED_PATH)
    keywords = parse_gkp_csv(Path(csv_path))

    merged: dict[str, dict[str, Any]] = {}
    if out_file.exists():
        try:
            prev = json.loads(out_file.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("keywords"), dict):
                merged.update(prev["keywords"])
        except (OSError, json.JSONDecodeError):
            pass
    merged.update(keywords)

    payload: dict[str, Any] = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "source_csv": str(csv_path),
        "imported_count": len(keywords),
        "total_keywords": len(merged),
        "keywords": merged,
    }
    atomic_write_json(out_file, payload)
    return payload


def load_gkp_metrics(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load imported GKP JSON or directly parse a GKP CSV path; return `{}` if absent."""
    target = Path(path or config.GKP_IMPORTED_PATH)
    if not target.exists():
        return {}
    if target.suffix.lower() in {".csv", ".tsv"}:
        return parse_gkp_csv(target)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(payload, dict) and isinstance(payload.get("keywords"), dict):
        return {
            str(k).strip().lower(): v
            for k, v in payload["keywords"].items()
            if isinstance(v, dict)
        }
    return {}
