"""Google Search Console import: replace assumptions with how your pages really perform."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import config
from utils.gkp import normalize_gkp_keyword
from utils.storage import atomic_write_json, load_json

_QUERY_HEADERS = {"top queries", "query", "queries"}


def _read_queries_csv(path: Path) -> str:
    """Return the queries table from a Search Console zip export or a plain CSV."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next((n for n in archive.namelist() if Path(n).name.lower() == "queries.csv"), None)
            if name is None:
                raise ValueError(f"{path} has no Queries.csv inside. Export from Performance > Queries.")
            return archive.read(name).decode("utf-8-sig")
    return path.read_text(encoding="utf-8-sig")


def _number(text: str) -> float:
    return float(text.replace(",", "").rstrip("%") or 0)


def import_gsc(source: Path, workspace: config.Workspace) -> dict[str, Any]:
    """Import clicks, impressions, and position per query. Each import replaces the previous one."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Search Console export not found: {path}")
    reader = csv.DictReader(io.StringIO(_read_queries_csv(path)))
    columns = {str(c).strip().lower(): c for c in reader.fieldnames or []}
    query_col = next((columns[c] for c in columns if c in _QUERY_HEADERS), None)
    if query_col is None or not {"clicks", "impressions", "position"} <= set(columns):
        raise ValueError(f"{path} does not look like a Search Console Queries export.")

    queries: dict[str, dict[str, float]] = {}
    for row in reader:
        keyword = normalize_gkp_keyword(row[query_col] or "")
        if keyword:
            queries[keyword] = {
                "clicks": _number(row[columns["clicks"]]),
                "impressions": _number(row[columns["impressions"]]),
                "position": _number(row[columns["position"]]),
            }
    atomic_write_json(
        workspace.gsc,
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "queries": queries,
        },
    )
    return {"queries": len(queries)}


def load_gsc(workspace: config.Workspace) -> dict[str, dict[str, float]]:
    """Return imported query performance keyed by keyword."""
    return load_json(workspace.gsc, {}).get("queries", {})


def measured_click_share(row: dict[str, float] | None) -> float | None:
    """Clicks per impression, once there are enough impressions to mean anything."""
    if not row or row["impressions"] < config.GSC_MIN_IMPRESSIONS:
        return None
    return row["clicks"] / row["impressions"]


def compute_calibration(pairs: list[tuple[float, float]]) -> float:
    """Median of measured/assumed click share; 1.0 until enough keywords have real data."""
    ratios = [measured / assumed for measured, assumed in pairs if assumed > 0]
    if len(ratios) < config.GSC_MIN_KEYWORDS_FOR_CALIBRATION:
        return 1.0
    low, high = config.GSC_CALIBRATION_BOUNDS
    return round(max(low, min(high, median(ratios))), 3)
