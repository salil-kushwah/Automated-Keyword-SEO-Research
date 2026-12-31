"""Stage 3: Serper.dev top-5 SERP fetcher and Gemini structured SERP auditor."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

import config
from utils.cache import DiskCache, compute_md5
from utils.llm import default_genai_client_factory, generate_structured_json

SERP_AUDIT_PROMPT_VERSION = "v2"


class SerpAuditResult(BaseModel):
    """Exact Pydantic structured output schema returned by Gemini SERP audit."""

    keyword: str
    has_clear_tool_intent: bool
    google_widget_blocks_clicks: bool
    weak_serp_score: int = Field(ge=1, le=10)
    weakness_reasons: list[str]
    estimated_rpm_tier: Literal["High", "Medium", "Low"]
    execution_type: Literal["Client-Side", "Oracle-Backend"]
    verdict: Literal["BUILD", "SKIP"]


def extract_serp_summary(serper_payload: dict[str, Any]) -> dict[str, Any]:
    """Extract top-5 organic results plus AnswerBox / KnowledgeGraph flags."""
    organic_raw = serper_payload.get("organic", []) or []
    organic_top5: list[dict[str, Any]] = []
    for idx, item in enumerate(organic_raw[: config.SERPER_NUM_RESULTS], start=1):
        link = str(item.get("link") or "")
        domain = urlparse(link).netloc.lower()
        organic_top5.append(
            {
                "position": int(item.get("position") or idx),
                "title": str(item.get("title") or ""),
                "link": link,
                "domain": domain,
                "snippet": str(item.get("snippet") or ""),
            }
        )

    answer_box = serper_payload.get("answerBox")
    knowledge_graph = serper_payload.get("knowledgeGraph")

    summary: dict[str, Any] = {
        "has_answer_box": bool(answer_box),
        "has_knowledge_graph": bool(knowledge_graph),
        "organic_results": organic_top5,
    }
    if isinstance(answer_box, dict) and answer_box:
        summary["answer_box"] = {
            k: answer_box.get(k)
            for k in ("title", "answer", "snippet", "link")
            if answer_box.get(k) is not None
        }
    if isinstance(knowledge_graph, dict) and knowledge_graph:
        summary["knowledge_graph"] = {
            k: knowledge_graph.get(k)
            for k in ("title", "type", "description")
            if knowledge_graph.get(k) is not None
        }
    return summary


def fetch_serper_serp(
    keyword: str,
    cache: DiskCache,
    serper_api_key: str | None = None,
    session: requests.Session | None = None,
) -> tuple[dict[str, Any], bool]:
    """Fetch top-5 US SERP from Serper.dev using MD5 disk cache."""
    cached = cache.get(keyword)
    if isinstance(cached, dict):
        return cached, True

    api_key = (serper_api_key if serper_api_key is not None else config.get_serper_api_key()).strip()
    if not api_key:
        raise RuntimeError(
            "SERPER_API_KEY is missing. Set it in .env before running uncached Step 3 queries."
        )

    http = session or requests.Session()
    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "q": keyword,
        "gl": config.SERPER_GL,
        "num": config.SERPER_NUM_RESULTS,
    }
    response = http.post(
        config.SERPER_URL,
        headers=headers,
        json=payload,
        timeout=config.SERPER_TIMEOUT_SEC,
    )
    response.raise_for_status()
    data = response.json()
    cache.set(
        keyword,
        data,
        metadata={"endpoint": config.SERPER_URL, "gl": config.SERPER_GL, "num": config.SERPER_NUM_RESULTS},
    )
    return data, False


def build_serp_audit_prompt(keyword: str, serp_summary: dict[str, Any]) -> str:
    """Build strict anti-hallucination SERP audit prompt for Gemini."""
    serp_json = json.dumps(serp_summary, indent=2, ensure_ascii=False)
    return (
        "You are an SEO micro-tool opportunity auditor.\n"
        "Evaluate ONLY the real Google SERP JSON provided below.\n"
        "STRICT RULES:\n"
        "1. Do NOT invent or mention any search volume numbers or keyword difficulty numbers.\n"
        "2. Base weak_serp_score (1-10, where 10 = weakest competition / easiest to outrank with a fast micro-tool) "
        "strictly on observed competitors: Reddit/Quora/forum threads, generic blog posts/listicles instead of dedicated interactive tools, "
        "outdated sites, or mismatched intent.\n"
        "3. Set has_clear_tool_intent=false and force verdict='SKIP' if ANY of the following apply:\n"
        "   a) The query is a troubleshooting, error, or review query (e.g., 'not uploading', 'review', 'fix').\n"
        "   b) The query is a homonym unrelated to web utilities (e.g., 'ssl tax rate', 'geometric/normal/binomial pdf' statistics).\n"
        "   c) The SERP is dominated by mobile app stores (Google Play / Apple App Store) for a native phone app rather than a web tool.\n"
        "4. Set google_widget_blocks_clicks=true if has_answer_box or has_knowledge_graph directly satisfies the user's need on Google itself "
        "(making a standalone site unlikely to earn clicks).\n"
        "5. Classify estimated_rpm_tier ('High', 'Medium', 'Low') from commercial/B2B/developer/fintech intent in the query and SERP.\n"
        "6. Classify execution_type as 'Client-Side' if a browser JS/WASM tool can perform the task locally (especially 'without upload' privacy tools), "
        "or 'Oracle-Backend' if server-side compute, external network lookups (DNS/SSL), or heavy processing is required.\n"
        "7. Set verdict='BUILD' only if has_clear_tool_intent is true, google_widget_blocks_clicks is false, and a micro-tool can realistically compete; otherwise 'SKIP'.\n\n"
        f"Target keyword: {keyword}\n"
        f"SERP JSON:\n{serp_json}\n"
    )


def audit_serp_with_gemini(
    keyword: str,
    serp_summary: dict[str, Any],
    cache: DiskCache,
    gemini_api_key: str | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    model_name: str = config.GEMINI_MODEL,
) -> tuple[SerpAuditResult, bool, Any | None]:
    """Audit extracted SERP data via Gemini structured output, using separate MD5 cache."""
    serp_md5 = compute_md5(serp_summary)
    cache_key = {
        "keyword": keyword,
        "model": model_name,
        "prompt_version": SERP_AUDIT_PROMPT_VERSION,
        "serp_md5": serp_md5,
    }
    cached = cache.get(cache_key)
    if isinstance(cached, dict):
        return SerpAuditResult.model_validate(cached), True, client

    prompt = build_serp_audit_prompt(keyword, serp_summary)
    api_key = gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
    audit, active_client = generate_structured_json(
        prompt=prompt,
        schema=SerpAuditResult,
        model_name=model_name,
        temperature=0.1,
        api_key=api_key,
        client=client,
        client_factory=client_factory,
    )

    # Preserve exact input keyword string and enforce SKIP when tool intent is unclear or widget blocks clicks.
    updates: dict[str, Any] = {"keyword": keyword}
    if not audit.has_clear_tool_intent or audit.google_widget_blocks_clicks:
        updates["verdict"] = "SKIP"
    audit = audit.model_copy(update=updates)
    cache.set(
        cache_key,
        audit.model_dump(),
        metadata={"model": model_name, "prompt_version": SERP_AUDIT_PROMPT_VERSION},
    )
    return audit, False, active_client


def _load_trend_candidates(input_path: Path, max_candidates: int) -> list[dict[str, Any]]:
    """Load surviving candidates from Stage 2 and cap to `max_candidates`."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 2 output not found at {input_path}. Run step 2 first."
        )
    data = json.loads(input_path.read_text(encoding="utf-8"))
    candidates = data.get("candidates", []) if isinstance(data, dict) else data
    if max_candidates > 0:
        return list(candidates[:max_candidates])
    return list(candidates)


def run_serp_audit(
    input_path: Path | None = None,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    max_candidates: int = config.MAX_SERP_CANDIDATES,
    serper_api_key: str | None = None,
    gemini_api_key: str | None = None,
    session: requests.Session | None = None,
    genai_client_factory: Callable[[str], Any] = default_genai_client_factory,
    gemini_delay_sec: float = config.GEMINI_DELAY_SEC,
) -> dict[str, Any]:
    """Run Stage 3 Serper fetch + Gemini SERP audit for top surviving candidates."""
    in_file = Path(input_path or config.TREND_FILTERED_PATH)
    out_file = Path(output_path or config.AUDITED_OPPORTUNITIES_PATH)
    base_cache_dir = Path(cache_dir or config.CACHE_DIR)
    serper_cache = DiskCache(base_cache_dir, namespace="serper")
    gemini_cache = DiskCache(base_cache_dir, namespace="gemini")

    candidates = _load_trend_candidates(in_file, max_candidates=max_candidates)
    http = session or requests.Session()
    gemini_client: Any | None = None

    serper_cache_hits = 0
    serper_calls = 0
    gemini_cache_hits = 0
    gemini_calls = 0
    opportunities: list[dict[str, Any]] = []

    for candidate in candidates:
        keyword = candidate["keyword"]
        raw_serp, serper_cached = fetch_serper_serp(
            keyword=keyword,
            cache=serper_cache,
            serper_api_key=serper_api_key,
            session=http,
        )
        if serper_cached:
            serper_cache_hits += 1
        else:
            serper_calls += 1

        serp_summary = extract_serp_summary(raw_serp)
        audit, gemini_cached, gemini_client = audit_serp_with_gemini(
            keyword=keyword,
            serp_summary=serp_summary,
            cache=gemini_cache,
            gemini_api_key=gemini_api_key,
            client=gemini_client,
            client_factory=genai_client_factory,
        )
        if gemini_cached:
            gemini_cache_hits += 1
        else:
            gemini_calls += 1
            if gemini_delay_sec > 0:
                time.sleep(gemini_delay_sec)

        opportunities.append(
            {
                **candidate,
                "has_answer_box": serp_summary["has_answer_box"],
                "has_knowledge_graph": serp_summary["has_knowledge_graph"],
                "top_domains": [r["domain"] for r in serp_summary["organic_results"] if r.get("domain")],
                "organic_results": serp_summary["organic_results"],
                "audit": audit.model_dump(),
            }
        )

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_candidates_cap": max_candidates,
        "audited_count": len(opportunities),
        "build_count": sum(1 for item in opportunities if item["audit"]["verdict"] == "BUILD"),
        "serper_cache_hits": serper_cache_hits,
        "serper_calls": serper_calls,
        "gemini_cache_hits": gemini_cache_hits,
        "gemini_calls": gemini_calls,
        "opportunities": opportunities,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload

