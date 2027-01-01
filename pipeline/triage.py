"""Cheap batch classification of keywords: topic, tool intent, backend need, medical, brand."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

import config
from utils.cache import DiskCache
from utils.filters import has_tool_word
from utils.llm import GeminiDailyQuotaError, default_genai_client_factory, generate_structured_json

TRIAGE_PROMPT_VERSION = "t2"
_BATCH_DELAY_SEC = config.GEMINI_DELAY_SEC

_SERVER_RE = re.compile(
    r"\b(?:redirects?|dns|whois|ssl|dmarc|spf|dkim|mx|sitemap|robots|meta tags?|open graph|hreflang|"
    r"canonical|backlinks?|broken links?|http headers?|website|domain|server|port|ip address)\b"
    r".*\b(?:check|checkers?|lookup|analy[sz]ers?|testers?|test|validators?|scanners?|finders?|monitor)\b"
    r"|^(?:url redirects?|(?:dns|whois|ip|mx) lookup)$",
    re.IGNORECASE,
)
_MEDICAL_RE = re.compile(
    r"\b(?:psa|bmi|gfr|egfr|dosage|dose|ovulation|pregnancy|due date|blood|cholesterol|insulin|"
    r"cancer|medical|symptoms?|a1c|creatinine|bac)\b",
    re.IGNORECASE,
)


class KeywordTriage(BaseModel):
    """One keyword's labels."""

    keyword: str
    topic: str
    is_tool_query: bool
    needs_server: bool
    is_medical: bool
    brand: str


class TriageBatch(BaseModel):
    items: list[KeywordTriage]


def heuristic_triage(keyword: str, fallback_topic: str = "general") -> dict[str, Any]:
    """Rule-based labels used when Gemini is unavailable."""
    return {
        "topic": fallback_topic,
        "is_tool_query": has_tool_word(keyword),
        "needs_server": bool(_SERVER_RE.search(keyword)),
        "is_medical": bool(_MEDICAL_RE.search(keyword)),
        "brand": "",
        "triage_source": "rules",
    }


def build_triage_prompt(keywords: list[str]) -> str:
    topics = "\n".join(f"    {name} = {meaning}" for name, meaning in config.TOPIC_DESCRIPTIONS.items())
    listing = "\n".join(f"- {kw}" for kw in keywords)
    return (
        "Label Google search keywords for someone who builds free browser tools.\n"
        "Return exactly one item per keyword, copying the keyword unchanged.\n"
        f"- topic: the name that fits best, judging what the searcher means ('psa calculator' is health). Names:\n{topics}\n"
        "- is_tool_query: true only if the searcher wants to USE an interactive tool, calculator, converter, "
        "test, or generator. False for information, products, places, or services.\n"
        "- needs_server: true if a web page cannot do it alone in the browser, e.g. it must fetch another "
        "website, query DNS, or check redirects.\n"
        "- is_medical: true if the result could influence a health decision.\n"
        "- brand: the company, product, or game named in the keyword, lowercase, else empty. "
        "File formats and standards (json, jwt, pdf) are not brands.\n\n"
        f"Keywords:\n{listing}\n"
    )


def triage_keywords(
    keywords: dict[str, str],
    *,
    cache_dir: Path | None = None,
    gemini_api_key: str | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    batch_delay_sec: float = _BATCH_DELAY_SEC,
) -> dict[str, dict[str, Any]]:
    """Label `{keyword: fallback_topic}`. Never raises: failed batches fall back to rules."""
    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="triage")
    valid_topics = {*config.INDUSTRY_CONFIGS, *config.EXTRA_TOPIC_RPM_USD}
    result: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for keyword in keywords:
        cached = cache.get({"keyword": keyword, "v": TRIAGE_PROMPT_VERSION})
        if isinstance(cached, dict):
            result[keyword] = cached
        else:
            pending.append(keyword)

    api_key = gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
    client: Any | None = None
    exhausted: set[str] = set()
    batches = [
        pending[i : i + config.TRIAGE_BATCH_SIZE] for i in range(0, len(pending), config.TRIAGE_BATCH_SIZE)
    ]
    for index, batch in enumerate(batches if api_key else []):
        if index and batch_delay_sec > 0:
            time.sleep(batch_delay_sec)
        try:
            parsed, client = generate_structured_json(
                prompt=build_triage_prompt(batch),
                schema=TriageBatch,
                model_name=config.GEMINI_MODEL,
                temperature=0.0,
                api_key=api_key,
                client=client,
                client_factory=client_factory,
                fallback_models=config.GEMINI_FALLBACK_MODELS,
                exhausted_models=exhausted,
            )
        except GeminiDailyQuotaError:
            print("  [Triage] Gemini daily quota reached; using rules for the rest.", flush=True)
            break
        except Exception as exc:  # noqa: BLE001 - triage is an aid, never a blocker
            print(f"  [Triage] Batch {index + 1}/{len(batches)} failed, using rules: {exc}", flush=True)
            continue
        wanted = set(batch)
        for item in parsed.items:
            keyword = item.keyword.strip().lower()
            if keyword not in wanted:
                continue
            labels = item.model_dump(exclude={"keyword"})
            labels["topic"] = item.topic if item.topic in valid_topics else keywords[keyword]
            labels["brand"] = item.brand.strip().lower()
            # Rules can only add a warning the model missed, never remove one.
            labels["needs_server"] = item.needs_server or bool(_SERVER_RE.search(keyword))
            labels["is_medical"] = item.is_medical or bool(_MEDICAL_RE.search(keyword))
            labels["triage_source"] = "gemini"
            cache.set({"keyword": keyword, "v": TRIAGE_PROMPT_VERSION}, labels)
            result[keyword] = labels

    for keyword, fallback in keywords.items():
        if keyword not in result:
            result[keyword] = heuristic_triage(keyword, fallback)
    return {k: {**labels, **config.KEYWORD_CORRECTIONS.get(k, {})} for k, labels in result.items()}
