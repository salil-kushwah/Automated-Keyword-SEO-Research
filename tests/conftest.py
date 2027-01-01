"""Shared fixtures: isolated folders, no network, no sleeping."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import config
from utils.domain_rank import DomainRanks


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests away from real data, real keys, and the internet."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setenv("SERPER_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("time.sleep", lambda _s: None)

    def _blocked(*_args, **_kwargs):
        raise requests.ConnectionError("network disabled in tests")

    monkeypatch.setattr(requests.Session, "request", _blocked)


@pytest.fixture
def workspace() -> config.Workspace:
    return config.get_workspace("us", "en")


@pytest.fixture
def ranks() -> DomainRanks:
    return DomainRanks({"giant.com": 500, "medium.org": 50_000})


def serp(domains: list[str], categories: list[str]) -> tuple[list[dict], list[dict]]:
    """Return matching `(organic_results, classifications)`."""
    organic = [
        {"position": i, "title": d, "link": f"https://{d}/page", "domain": d, "snippet": ""}
        for i, d in enumerate(domains, start=1)
    ]
    labels = [{"position": i, "domain": d, "category": c} for i, (d, c) in enumerate(zip(domains, categories), 1)]
    return organic, labels


def audited_row(keyword: str, domains: list[str] | None = None, categories: list[str] | None = None, **audit) -> dict:
    domains = domains or [f"{keyword.replace(' ', '')}{i}.net" for i in range(5)]
    organic, labels = serp(domains, categories or ["small_site_tool"] * len(domains))
    return {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "keyword": keyword,
        "industry": "dev_ai",
        "organic_results": organic,
        "related_searches": [],
        "people_also_ask": [],
        "audit": {
            "has_clear_tool_intent": True,
            "is_navigational": False,
            "google_widget_blocks_clicks": False,
            "answered_by_one_line_fact": False,
            "result_classifications": labels,
            "weakness_reasons": [],
            "execution_type": "Client-Side",
            **audit,
        },
    }


def gemini_client(*responses):
    """Fake client returning (or raising) each response in turn."""
    queue = list(responses)
    calls: list[str] = []

    def generate_content(model, contents, config):  # noqa: A002 - SDK argument name
        calls.append(model)
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(parsed=item, text="")

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content), calls=calls)
