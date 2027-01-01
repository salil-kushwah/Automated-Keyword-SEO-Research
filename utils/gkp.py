"""Google Keyword Planner export importer: search volume ranges, CPC, and year-on-year change."""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from utils.storage import atomic_write_json, load_json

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
_COMP_LABEL_HEADERS = {"competition"}
_COMP_INDEX_HEADERS = {"competition (indexed value)"}
_YOY_HEADERS = {"yoy change"}
_THREE_MONTH_HEADERS = {"three month change"}
_FORBIDDEN_CHARS_RE = re.compile(r"[^\w\s.'&+#/-]")
_FREE_TIER_BUCKET_BOUNDS: dict[int, tuple[int, int]] = {
    5: (0, 10),
    50: (10, 100),
    500: (100, 1_000),
    5_000: (1_000, 10_000),
    50_000: (10_000, 100_000),
    500_000: (100_000, 1_000_000),
    5_000_000: (1_000_000, 10_000_000),
}


def normalize_gkp_keyword(keyword: str) -> str:
    """Normalize to the form Keyword Planner accepts and echoes back."""
    return " ".join(_FORBIDDEN_CHARS_RE.sub(" ", str(keyword).lower()).split())


def likely_volume(low: int, high: int) -> int:
    """Geometric mean: the sensible middle of a 10x-wide range (100-1,000 -> 316)."""
    return int(round(math.sqrt(max(1, low) * max(1, high))))


def parse_percent_change(raw: Any) -> float | None:
    """Parse `-90%` into -90.0. Returns None for blank or infinite changes."""
    text = str(raw or "").strip().replace(",", "").rstrip("%")
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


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

    Returns `(likely_or_exact, range_min, range_max, is_range)`.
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
        return likely_volume(0, hi_int), 0, hi_int, True

    parts = _RANGE_SEP_RE.split(text)
    if len(parts) == 2 and parts[0] and parts[1]:
        lo = _parse_shorthand_number(parts[0])
        hi = _parse_shorthand_number(parts[1])
        if lo is not None and hi is not None:
            lo_int = int(round(min(lo, hi)))
            hi_int = int(round(max(lo, hi)))
            return likely_volume(lo_int, hi_int), lo_int, hi_int, True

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
    comp_col = _pick_col(_COMP_LABEL_HEADERS)
    comp_idx_col = _pick_col(_COMP_INDEX_HEADERS)
    yoy_col = _pick_col(_YOY_HEADERS)
    three_month_col = _pick_col(_THREE_MONTH_HEADERS)
    month_cols = [
        col for col in reader.fieldnames if col is not None and col.strip().lower().startswith("searches:")
    ]

    if kw_col is None:
        raise ValueError("Keyword column missing from Google Keyword Planner CSV.")

    parsed: dict[str, dict[str, Any]] = {}
    for row in reader:
        raw_kw = normalize_gkp_keyword(row.get(kw_col) or "")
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
            vol = likely_volume(vol_min, vol_max)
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
            "gkp_competition_index": parse_percent_change(row.get(comp_idx_col)) if comp_idx_col else None,
            "yoy_change_pct": parse_percent_change(row.get(yoy_col)) if yoy_col else None,
            "three_month_change_pct": parse_percent_change(row.get(three_month_col)) if three_month_col else None,
        }
        existing = parsed.get(raw_kw)
        if existing is None or (
            (entry["monthly_searches"] or -1) > (existing["monthly_searches"] or -1)
            or (existing["cpc"] is None and entry["cpc"] is not None)
        ):
            parsed[raw_kw] = entry

    return parsed


def _collect_exports(source: Path) -> list[Path]:
    """Return export files for a file or folder, oldest first so newer data wins."""
    if source.is_dir():
        files = [f for f in source.iterdir() if f.suffix.lower() in {".csv", ".tsv"} and f.is_file()]
        # A folder may hold unrelated CSVs; Keyword Planner names its exports "Keyword Stats ...".
        files = [f for f in files if f.name.lower().startswith("keyword stats")]
        if not files:
            raise FileNotFoundError(f"No 'Keyword Stats*.csv' exports found in {source}")
        # The export timestamp is in the file name, so name order is date order.
        return sorted(files, key=lambda f: f.name)
    if not source.exists():
        raise FileNotFoundError(f"Google Keyword Planner CSV not found: {source}")
    return [source]


def import_gkp(source: Path, output_path: Path) -> dict[str, Any]:
    """Import one export, or every `Keyword Stats*.csv` in a folder, into `output_path`."""
    files = _collect_exports(Path(source))
    merged = load_gkp_metrics(output_path)
    before = len(merged)
    imported: set[str] = set()
    for file in files:
        for keyword, entry in parse_gkp_csv(file).items():
            imported.add(keyword)
            previous = merged.get(keyword)
            # Never let a blank re-export erase a known volume.
            if previous and previous.get("monthly_searches") is not None and entry["monthly_searches"] is None:
                continue
            merged[keyword] = {**entry, "source_file": file.name}

    payload: dict[str, Any] = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "files": [f.name for f in files],
        "imported_count": len(imported),
        "new_count": len(merged) - before,
        "total_keywords": len(merged),
        "keywords": merged,
    }
    atomic_write_json(output_path, payload)
    return payload


def load_gkp_metrics(path: Path) -> dict[str, dict[str, Any]]:
    """Load imported metrics keyed by normalized keyword (`{}` if nothing is imported)."""
    payload = load_json(path, {})
    return {
        normalize_gkp_keyword(k): v
        for k, v in (payload.get("keywords") or {}).items()
        if isinstance(v, dict)
    }


_SAME_ACTION = {
    "checker": "check",
    "checking": "check",
    "tester": "test",
    "converter": "convert",
    "conversion": "convert",
    "calculation": "calculator",
    "creator": "generator",
    "create": "generator",
}


def _squashed_key(keyword: str) -> str:
    """Ignore spaces and punctuation: Planner returns "6/3 wire" as "6 3 wire"."""
    return re.sub(r"[\s/_-]", "", keyword)


def _variant_key(keyword: str) -> str:
    """Match close variants that Planner folds into one row ("dkim checker" -> "dkim check")."""
    tokens = [_SAME_ACTION.get(t, t) for t in re.split(r"[\s/_-]+", keyword) if t]
    # Word order carries meaning only in conversions ("binary to text" is not "text to binary").
    return " ".join(tokens if "to" in tokens else sorted(tokens))


class GkpLookup:
    """Find a keyword's metrics even when Planner answered under a respelled or folded variant."""

    def __init__(self, metrics: dict[str, dict[str, Any]]) -> None:
        self._exact = metrics
        self._squashed: dict[str, dict[str, Any]] = {}
        self._variants: dict[str, dict[str, Any]] = {}
        for keyword, entry in metrics.items():
            for index, key in ((self._squashed, _squashed_key(keyword)), (self._variants, _variant_key(keyword))):
                current = index.get(key)
                if current is None or (entry.get("monthly_searches") or -1) > (current.get("monthly_searches") or -1):
                    index[key] = entry

    def get(self, keyword: str) -> dict[str, Any] | None:
        """Return the entry for `keyword`; an exact answer always wins, even "no data"."""
        for index, key in (
            (self._exact, keyword),
            (self._squashed, _squashed_key(keyword)),
            (self._variants, _variant_key(keyword)),
        ):
            if key in index:
                return index[key]
        return None


def load_gkp_lookup(path: Path) -> GkpLookup:
    """Load imported metrics for reading."""
    return GkpLookup(load_gkp_metrics(path))


def same_searches_key(entry: dict[str, Any] | None) -> tuple[Any, ...] | None:
    """Identify keywords Planner treats as the same searches.

    Synonyms ("dscr calculator", "debt service coverage ratio calculator") come back with identical
    bids to the cent. Returns None when there are no bids to compare.
    """
    if not entry or entry.get("cpc_low") is None or entry.get("cpc_high") is None:
        return None
    return (
        entry.get("monthly_searches"),
        entry["cpc_low"],
        entry["cpc_high"],
        entry.get("gkp_competition_index"),
        entry.get("currency"),
    )
