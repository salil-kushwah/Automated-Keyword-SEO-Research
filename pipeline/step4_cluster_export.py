"""Stage 4: Multi-industry Pandas ranking and 30-tool Gemini site blueprint generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel

import config
from utils.cache import DiskCache, compute_md5
from utils.llm import default_genai_client_factory, generate_structured_json

BLUEPRINT_PROMPT_VERSION = "v2"


class BlueprintToolPlan(BaseModel):
    """Execution plan for an individual micro-tool inside a niche hub."""

    keyword: str
    tool_name: str
    execution_type: Literal["Client-Side", "Oracle-Backend"]
    mvp_scope: str
    differentiator: str


class NicheCluster(BaseModel):
    """A cohesive multi-tool niche website cluster."""

    niche_name: str
    site_concept: str
    target_audience: str
    primary_rpm_tier: Literal["High", "Medium", "Low"]
    monetization_strategy: str
    shared_architecture: str
    internal_linking_strategy: str
    tools: list[BlueprintToolPlan]


class SiteBlueprint(BaseModel):
    """Structured blueprint grouping top micro-tools into cohesive single-domain hubs."""

    executive_summary: str
    top_recommended_hub: str = ""
    clusters: list[NicheCluster]
    recommended_build_order: list[str]


def compute_composite_score(row: dict[str, Any]) -> float:
    """Compute a deterministic ranking score strictly from observed Stage 2 & 3 fields."""
    weak_serp = float(row.get("weak_serp_score", 0))
    raw_norm = row.get("normalized_interest")
    demand_interest = float(raw_norm if raw_norm is not None else row.get("avg_interest", 0.0))
    trend_slope = str(row.get("trend_slope", "stable"))
    rpm_tier = str(row.get("estimated_rpm_tier", "Low"))
    execution_type = str(row.get("execution_type", "Oracle-Backend"))
    widget_blocked = bool(row.get("google_widget_blocks_clicks", False))
    verdict = str(row.get("verdict", "SKIP"))

    base = (weak_serp * 10.0 * config.SCORE_WEIGHT_WEAK_SERP) + (
        demand_interest * config.SCORE_WEIGHT_DEMAND
    )
    score = (
        base
        + config.TREND_BONUSES.get(trend_slope, 0.0)
        + config.RPM_BONUSES.get(rpm_tier, 0.0)
        + config.EXECUTION_BONUSES.get(execution_type, 0.0)
        + (config.WIDGET_BLOCK_PENALTY if widget_blocked else 0.0)
        + (config.SKIP_VERDICT_PENALTY if verdict != "BUILD" else 0.0)
    )
    return round(max(0.0, score), 2)


def rank_opportunities_dataframe(opportunities: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten Stage 3 opportunities into a ranked Pandas DataFrame."""
    columns = [
        "rank",
        "keyword",
        "industry",
        "composite_score",
        "verdict",
        "has_clear_tool_intent",
        "weak_serp_score",
        "estimated_rpm_tier",
        "execution_type",
        "google_widget_blocks_clicks",
        "normalized_interest",
        "avg_interest",
        "peak_interest",
        "trend_slope",
        "trend_slope_value",
        "has_answer_box",
        "has_knowledge_graph",
        "weakness_reasons",
        "top_domains",
        "seed",
        "modifier",
    ]
    if not opportunities:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for item in opportunities:
        audit = item.get("audit", {})
        flat = {
            "keyword": item.get("keyword", ""),
            "industry": str(item.get("industry") or "general"),
            "verdict": audit.get("verdict", "SKIP"),
            "has_clear_tool_intent": bool(audit.get("has_clear_tool_intent", True)),
            "weak_serp_score": int(audit.get("weak_serp_score", 1)),
            "estimated_rpm_tier": audit.get("estimated_rpm_tier", "Low"),
            "execution_type": audit.get("execution_type", "Oracle-Backend"),
            "google_widget_blocks_clicks": bool(audit.get("google_widget_blocks_clicks", False)),
            "normalized_interest": float(
                item["normalized_interest"]
                if item.get("normalized_interest") is not None
                else item.get("avg_interest", 0.0)
            ),
            "avg_interest": float(item.get("avg_interest", 0.0)),
            "peak_interest": float(item.get("peak_interest", 0.0)),
            "trend_slope": item.get("trend_slope", "stable"),
            "trend_slope_value": float(item.get("trend_slope_value", 0.0)),
            "has_answer_box": bool(item.get("has_answer_box", False)),
            "has_knowledge_graph": bool(item.get("has_knowledge_graph", False)),
            "weakness_reasons": " | ".join(audit.get("weakness_reasons", [])),
            "top_domains": " | ".join(item.get("top_domains", [])),
            "seed": item.get("seed", ""),
            "modifier": item.get("modifier", ""),
        }
        flat["composite_score"] = compute_composite_score(flat)
        flat["_verdict_priority"] = 1 if flat["verdict"] == "BUILD" else 0
        rows.append(flat)

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["_verdict_priority", "composite_score", "weak_serp_score", "normalized_interest"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    df = df.drop(columns=["_verdict_priority"])
    return df[columns]


def build_blueprint_prompt(top_tools: list[dict[str, Any]]) -> str:
    """Build prompt asking Gemini to cluster top BUILD tools across industries and pick #1 hub."""
    tools_json = json.dumps(top_tools, indent=2, ensure_ascii=False)
    return (
        "You are a micro-SaaS & programmatic SEO portfolio architect.\n"
        "Compare the top-ranked BUILD micro-tools across their industries and group them into cohesive single-domain "
        "niche website hubs (3-8 hubs).\n"
        "STRICT RULES:\n"
        "1. Use ONLY the provided keywords, industries, and metrics; do NOT invent search volume or keyword difficulty numbers.\n"
        "2. Every keyword in the input list must appear in a cluster's `tools` list.\n"
        "3. Tailor `shared_architecture` and `monetization_strategy` to the cluster's dominant `execution_type` "
        "(Client-Side vs Oracle-Backend) and `estimated_rpm_tier`.\n"
        "4. Highlight concrete differentiators grounded in `weakness_reasons` and `top_domains`.\n"
        "5. Set `top_recommended_hub` to the single #1 overall hub to build first (explaining why in `executive_summary` "
        "based on weak SERP scores, High RPM, Client-Side low maintenance, and cross-tool internal linking potential).\n\n"
        f"Top Tools Data:\n{tools_json}\n"
    )


def generate_site_blueprint(
    top_tools: list[dict[str, Any]],
    cache: DiskCache,
    gemini_api_key: str | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    model_name: str = config.GEMINI_MODEL,
) -> tuple[SiteBlueprint, bool]:
    """Cluster top BUILD tools into cohesive niche site hubs via Gemini structured output."""
    if not top_tools:
        return (
            SiteBlueprint(
                executive_summary="No audited BUILD tools were available to build a site blueprint.",
                top_recommended_hub="",
                clusters=[],
                recommended_build_order=[],
            ),
            True,
        )

    payload_md5 = compute_md5(top_tools)
    cache_key = {
        "model": model_name,
        "prompt_version": BLUEPRINT_PROMPT_VERSION,
        "tools_md5": payload_md5,
    }
    cached = cache.get(cache_key)
    if isinstance(cached, dict):
        return SiteBlueprint.model_validate(cached), True

    prompt = build_blueprint_prompt(top_tools)
    api_key = gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
    blueprint, _ = generate_structured_json(
        prompt=prompt,
        schema=SiteBlueprint,
        model_name=model_name,
        temperature=0.2,
        api_key=api_key,
        client=client,
        client_factory=client_factory,
        fallback_models=config.GEMINI_FALLBACK_MODELS,
    )

    cache.set(
        cache_key,
        blueprint.model_dump(),
        metadata={"model": model_name, "prompt_version": BLUEPRINT_PROMPT_VERSION},
    )
    return blueprint, False


def render_blueprint_markdown(
    top_df: pd.DataFrame,
    blueprint: SiteBlueprint,
    total_audited: int,
) -> str:
    """Render ranked top BUILD tools + Gemini niche clusters into a clean Markdown blueprint."""
    lines: list[str] = [
        "# SEO Micro-Tool Portfolio & Site Blueprint",
        "",
        f"_Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
        f"Audited candidates: {total_audited} | Blueprint tools: {len(top_df)}_",
        "",
        "> **Metric Grounding Note:** All demand (`normalized_interest`, `avg_interest`, `trend_slope`) and competition "
        "(`weak_serp_score`, top domains, Google widgets) signals come strictly from real HTTP responses "
        "(Google Autocomplete, Google Trends 5-year US data normalized against each industry's benchmark, and Serper.dev top-5 SERPs). "
        "No search volume or keyword difficulty metrics were fabricated.",
        "",
        "## Executive Summary",
        "",
        blueprint.executive_summary,
        "",
    ]

    if blueprint.top_recommended_hub:
        lines.extend(
            [
                f"**#1 Recommended Hub to Build First:** {blueprint.top_recommended_hub}",
                "",
            ]
        )

    lines.extend(
        [
            "## Top Ranked BUILD Micro-Tools",
            "",
            "| Rank | Keyword | Industry | Score | Verdict | Weak SERP | Norm Interest | 5y Raw Avg | Trend | RPM | Execution |",
            "|---:|---|---|---:|---|---:|---:|---:|---|---|---|",
        ]
    )

    if top_df.empty:
        lines.append("| — | _No BUILD-verdict tools available_ | — | — | — | — | — | — | — | — | — |")
    else:
        for _, row in top_df.iterrows():
            norm_val = row.get("normalized_interest", row["avg_interest"])
            industry_val = row.get("industry", "general")
            lines.append(
                f"| {int(row['rank'])} | `{row['keyword']}` | {industry_val} | {row['composite_score']:.2f} | "
                f"{row['verdict']} | {int(row['weak_serp_score'])}/10 | {norm_val:.1f} | "
                f"{row['avg_interest']:.1f} | {row['trend_slope']} | {row['estimated_rpm_tier']} | {row['execution_type']} |"
            )

    lines.extend(["", "## Cohesive Niche Site Clusters", ""])
    if not blueprint.clusters:
        lines.append("_No clusters generated._")
    else:
        for idx, cluster in enumerate(blueprint.clusters, start=1):
            lines.extend(
                [
                    f"### {idx}. {cluster.niche_name}",
                    "",
                    f"- **Site Concept:** {cluster.site_concept}",
                    f"- **Target Audience:** {cluster.target_audience}",
                    f"- **Primary RPM Tier:** {cluster.primary_rpm_tier}",
                    f"- **Monetization Strategy:** {cluster.monetization_strategy}",
                    f"- **Shared Architecture:** {cluster.shared_architecture}",
                    f"- **Internal Linking Strategy:** {cluster.internal_linking_strategy}",
                    "",
                    "#### Included Micro-Tools",
                    "",
                ]
            )
            for tool in cluster.tools:
                lines.append(
                    f"- **{tool.tool_name}** (`{tool.keyword}` — _{tool.execution_type}_): "
                    f"{tool.mvp_scope} **Differentiator:** {tool.differentiator}"
                )
            lines.append("")

    if blueprint.recommended_build_order:
        lines.extend(["## Recommended Build Order", ""])
        for step_num, item in enumerate(blueprint.recommended_build_order, start=1):
            lines.append(f"{step_num}. {item}")
        lines.append("")

    return "\n".join(lines)


def _load_audited_opportunities(
    input_path: Path,
    industry: str = "all",
) -> list[dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 3 output not found at {input_path}. Run step 3 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    opps = list(data.get("opportunities", [])) if isinstance(data, dict) else list(data)
    if industry == "all":
        return opps
    return [o for o in opps if str(o.get("industry") or "general") == industry]


def run_cluster_and_export(
    input_path: Path | None = None,
    csv_output_path: Path | None = None,
    blueprint_output_path: Path | None = None,
    cache_dir: Path | None = None,
    industry: str = "all",
    top_n: int = config.TOP_BLUEPRINT_COUNT,
    gemini_api_key: str | None = None,
    genai_client_factory: Callable[[str], Any] = default_genai_client_factory,
) -> dict[str, Any]:
    """Run Stage 4 Pandas ranking, CSV export, and Gemini multi-industry blueprint generation."""
    in_file = Path(input_path or config.AUDITED_OPPORTUNITIES_PATH)
    csv_file = Path(csv_output_path or config.WINNING_TOOLS_CSV_PATH)
    md_file = Path(blueprint_output_path or config.SITE_BLUEPRINT_MD_PATH)
    blueprint_cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="blueprint")

    opportunities = _load_audited_opportunities(in_file, industry=industry)
    ranked_df = rank_opportunities_dataframe(opportunities)

    csv_file.parent.mkdir(parents=True, exist_ok=True)
    ranked_df.to_csv(csv_file, index=False, encoding="utf-8")

    build_df = ranked_df[ranked_df["verdict"] == "BUILD"]
    top_df = build_df.head(top_n).copy()
    top_tools_payload = top_df.to_dict(orient="records")
    blueprint, blueprint_cached = generate_site_blueprint(
        top_tools=top_tools_payload,
        cache=blueprint_cache,
        gemini_api_key=gemini_api_key,
        client_factory=genai_client_factory,
    )

    markdown = render_blueprint_markdown(
        top_df=top_df,
        blueprint=blueprint,
        total_audited=len(ranked_df),
    )
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text(markdown, encoding="utf-8")

    return {
        "total_ranked": len(ranked_df),
        "total_build": len(build_df),
        "top_blueprint_count": len(top_df),
        "cluster_count": len(blueprint.clusters),
        "top_recommended_hub": blueprint.top_recommended_hub,
        "blueprint_cache_hit": blueprint_cached,
        "csv_path": str(csv_file),
        "blueprint_path": str(md_file),
    }
