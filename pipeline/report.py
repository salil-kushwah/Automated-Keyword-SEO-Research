"""Render the build plan from measured facts only. No AI-written claims."""

from __future__ import annotations

import calendar
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import config

MAX_TOOLS_PER_SITE = 15


def _slug(keyword: str) -> str:
    return "/" + re.sub(r"[^a-z0-9]+", "-", keyword.lower()).strip("-")


def _volume(row: dict[str, Any]) -> str:
    if row["volume_likely"] is None:
        return "unknown"
    if row["volume_low"] == row["volume_high"]:
        return f"{row['volume_likely']:,}"
    return f"{row['volume_low']:,}-{row['volume_high']:,}"


def _money(row: dict[str, Any]) -> str:
    return f"${row['revenue_low']:,.2f} / ${row['revenue_likely']:,.2f} / ${row['revenue_high']:,.2f}"


def group_sites(rows: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group tools by topic, because one focused site per topic ranks better than a mixed one."""
    sites: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sites[row["topic"]].append(row)
    return sorted(sites.items(), key=lambda s: -sum(r["revenue_likely"] for r in s[1]))


def render_report(
    rows: list[dict[str, Any]],
    *,
    workspace: config.Workspace,
    calibration: float,
    unchecked_medical: list[dict[str, Any]] | None = None,
) -> str:
    """Return the Markdown build plan."""
    build = [r for r in rows if r["verdict"] == "BUILD"]
    review = [r for r in rows if r["verdict"] == "REVIEW"]
    needs_volume = sum(r["verdict"] == "NEEDS_VOLUME" for r in rows)
    calibrated = (
        f"Click shares are adjusted x{calibration} from your Search Console data."
        if calibration != 1.0
        else "Click shares are assumptions until you import Search Console data."
    )
    lines = [
        "# Micro-Tool Build Plan",
        "",
        f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC | market {workspace.gl}/{workspace.hl} | "
        f"{len(rows)} keywords ranked | {len(build)} BUILD | {len(review)} REVIEW_",
        "",
        "**How to read this**",
        "",
        "- **Volume** is Google Keyword Planner data. Free accounts only give ranges.",
        "- **Difficulty** (0-100) combines how popular the ranking sites are with how many tools already rank. "
        "It does not measure backlinks.",
        "- **Revenue** is low / likely / high per month for that one keyword, once the page has settled. "
        f"{calibrated} Ad rates are assumptions set in `config.py`. Use it to compare ideas, not to forecast income.",
        "",
    ]
    if needs_volume:
        lines += [f"> {needs_volume} audited keywords still need Keyword Planner volume.", ""]
    sites = group_sites(build)
    if build:
        lines += ["## Sites, best first", "", "| Site topic | Tools | Likely revenue/mo | Start with |", "|---|---:|---:|---|"]
    else:
        lines.append("No keyword currently qualifies as BUILD.")
    for topic, tools in sites:
        total = sum(r["revenue_likely"] for r in tools)
        lines.append(f"| {topic} | {len(tools)} | ${total:,.2f} | {tools[0]['keyword']} |")

    for topic, tools in sites:
        lines += [
            "",
            f"## {topic}",
            "",
            "| # | Keyword | Score | Searches/mo | Difficulty | Revenue/mo (low / likely / high) | Trend | Server? |",
            "|---:|---|---:|---:|---:|---:|---|---|",
        ]
        for row in tools:
            lines.append(
                f"| {row['rank']} | {row['keyword']} | {row['score']:.0f} | {_volume(row)} | "
                f"{row['difficulty']:.0f} | {_money(row)} | {row['trend']} | {'yes' if row['needs_server'] else 'no'} |"
            )
        for row in tools[:MAX_TOOLS_PER_SITE]:
            lines += ["", f"### {row['keyword']}", "", f"- **Page:** `{_slug(row['keyword'])}`"]
            if row["variants"]:
                lines.append(f"- **Same page also targets:** {', '.join(row['variants'])}")
            if row["companions"]:
                lines.append(f"- **Link to companion page:** {', '.join(row['companions'])}")
            if row["weak_tool_sites"]:
                lines.append(f"- **Small sites ranking (study these):** {', '.join(row['weak_tool_sites'][:5])}")
            if row["weaknesses"]:
                lines.append(f"- **Seen on page one (AI-read, check yourself):** {'; '.join(row['weaknesses'][:3])}")
            if row["questions"]:
                lines.append(f"- **Questions to answer on the page:** {' / '.join(row['questions'][:4])}")
            if row["peak_months"]:
                lines.append(f"- **Peaks in:** {', '.join(calendar.month_abbr[m] for m in row['peak_months'])}")
            if row["risks"]:
                lines.append(f"- **Risks:** {'; '.join(row['risks'])}")

    if review:
        lines += ["", "## Needs your judgement", ""]
        lines += [f"- **{r['keyword']}** ({_volume(r)} searches/mo): {r['reason']}" for r in review]
    if unchecked_medical:
        lines += [
            "",
            "## Medical keywords left out",
            "",
            f"{len(unchecked_medical)} medical searches have enough volume but were never checked on Google, because "
            "they need expert-checked content. If one is not really medical, correct it in `KEYWORD_CORRECTIONS` in "
            "`config.py` and the next audit will include it.",
            "",
        ]
        lines += [f"- {c['keyword']} ({c['volume_low']:,}+ searches/mo)" for c in unchecked_medical]
    return "\n".join([*lines, ""])
