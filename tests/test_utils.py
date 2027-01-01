"""Cache, storage, filters, LLM retries, exchange rates, and domain ranks."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import config
import utils.cache as cache_mod
from tests.conftest import gemini_client
from utils.cache import DiskCache
from utils.domain_rank import load_domain_ranks, rank_to_strength
from utils.filters import (
    canonicalize_for_dedup,
    extract_root_domain,
    has_stale_year,
    has_tool_word,
    is_google_native_tool,
    matches_blocklist,
)
from utils.fx import get_fx_to_usd
from utils.llm import GeminiDailyQuotaError, generate_structured_json
from utils.storage import atomic_write_json, load_json, upsert_records


def test_disk_cache_md5_keying_and_namespaces(tmp_path: Path) -> None:
    ac_cache = DiskCache(tmp_path / "cache", namespace="autocomplete")
    serper_cache = DiskCache(tmp_path / "cache", namespace="serper")

    query = "pdf converter without upload"
    expected_md5 = hashlib.md5(query.encode("utf-8")).hexdigest()

    ac_cache.set(query, {"xml": "<toplevel/>"})
    serper_cache.set(query, {"organic": []})

    assert ac_cache.path_for(query).name == f"{expected_md5}.json"
    assert ac_cache.path_for(query) != serper_cache.path_for(query)
    assert ac_cache.get(query) == {"xml": "<toplevel/>"}
    assert serper_cache.get(query) == {"organic": []}
    assert ac_cache.get("nonexistent query") is None


def test_disk_cache_handles_corrupt_json(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache", namespace="serper")
    path = cache.path_for("broken")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    assert cache.get("broken") is None
    assert cache.has("broken") is False


def test_cache_expiry_per_namespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: now)
    autocomplete, serper = DiskCache(tmp_path, "autocomplete"), DiskCache(tmp_path, "serper")
    autocomplete.set("q", 1)
    serper.set("q", 1)
    monkeypatch.setattr(cache_mod, "get_utc_now", lambda: now + timedelta(days=400))
    assert autocomplete.get("q") is None
    assert serper.get("q") == 1  # paid data never expires


def test_atomic_write_waits_out_a_file_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real, attempts = os.replace, []

    def flaky(src, dst):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("locked by OneDrive")
        real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    atomic_write_json(tmp_path / "a.json", {"ok": True})
    assert load_json(tmp_path / "a.json", {}) == {"ok": True}


def test_corrupt_data_file_is_reported_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt"):
        upsert_records(path, list_key="keywords", new_records=[])
    assert load_json(tmp_path / "missing.json", {}) == {}


def test_upsert_keeps_old_rows_and_drops_old_schema(tmp_path: Path) -> None:
    path = tmp_path / "rows.json"
    atomic_write_json(path, {"rows": [{"keyword": "a", "schema_version": 2}, {"keyword": "old"}]})
    rows = upsert_records(
        path, list_key="rows", new_records=[{"keyword": "B", "schema_version": 2}], expected_schema_version=2
    )
    assert [r["keyword"] for r in rows] == ["a", "B"]


@pytest.mark.parametrize(
    ("keyword", "blocked"),
    [
        ("pricing calculator", False),
        ("salary calculator", False),
        ("error rate calculator", False),
        ("prefix calculator", False),
        ("stripe pricing", True),
        ("fix pdf", True),
        ("jwt calculator login", True),
        ("dmarc checker reddit", True),
        ("", True),
    ],
)
def test_blocklist_keeps_real_tools(keyword: str, blocked: bool) -> None:
    assert matches_blocklist(keyword) is blocked


def test_tool_words() -> None:
    assert all(map(has_tool_word, ["cps test", "px to rem", "sea freight calculator", "json editor"]))
    assert not any(map(has_tool_word, ["south euclid", "get a quote", "ro ro", "how to cook", "shipping to belgium"]))


def test_stale_years_allow_tax_season_and_units() -> None:
    assert has_stale_year("fee calculator 2026", current_year=2027)
    assert not has_stale_year("tax calculator 2026", current_year=2027)
    assert not has_stale_year("2000 watt solar generator", current_year=2027)


def test_google_native_tools() -> None:
    assert is_google_native_tool("inches to cm")
    assert is_google_native_tool("mortgage calculator")
    assert is_google_native_tool("russian to french")
    assert is_google_native_tool("pounds to kilograms weight")
    assert is_google_native_tool("bytes to gb")
    assert is_google_native_tool("show calculator")
    assert not is_google_native_tool("roof calculator")
    assert not is_google_native_tool("commercial mortgage calculator")


def test_canonical_form_keeps_direction() -> None:
    assert canonicalize_for_dedup("free cps tests online") == canonicalize_for_dedup("cps test")
    assert canonicalize_for_dedup("px to rem") != canonicalize_for_dedup("rem to px")


def test_free_hosting_subdomains_are_separate_sites() -> None:
    assert extract_root_domain("foo.github.io") == "foo.github.io"
    assert extract_root_domain("www.a.b.vercel.app") == "b.vercel.app"
    assert extract_root_domain("https://apps.irs.gov/x") == "irs.gov"
    assert extract_root_domain("www.shop.co.uk") == "shop.co.uk"


def test_fx_uses_live_rate_then_cache_then_fallback(tmp_path: Path) -> None:
    calls = []

    def get(url, **kwargs):
        calls.append(kwargs["params"]["base"])
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"rates": {"USD": 0.012}})

    session = SimpleNamespace(get=get)
    assert get_fx_to_usd("USD") == (1.0, "usd")
    assert get_fx_to_usd("INR", tmp_path, session) == (0.012, "ecb")
    assert get_fx_to_usd("INR", tmp_path, session) == (0.012, "ecb")
    assert calls == ["INR"]
    # Network is disabled in tests, so these use the built-in table or admit ignorance.
    assert get_fx_to_usd("EUR", tmp_path) == (config.FALLBACK_FX_TO_USD["EUR"], "fallback")
    assert get_fx_to_usd("XYZ", tmp_path) == (None, "unknown")


def test_domain_ranks_download_and_lookup(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("top-1m.csv", "1,google.com\n400000,hobby.net\n133,github.io\n")
    session = SimpleNamespace(
        get=lambda *_a, **_k: SimpleNamespace(content=buffer.getvalue(), raise_for_status=lambda: None)
    )
    ranks = load_domain_ranks(["www.google.com", "hobby.net", "me.github.io"], tmp_path, session)
    assert ranks.rank("maps.google.com") == 1
    assert ranks.is_weak("hobby.net") and not ranks.is_weak("google.com")
    assert ranks.rank("me.github.io") is None  # not credited with GitHub's own popularity
    # The saved copy works offline; with no copy at all the failure is explicit.
    assert load_domain_ranks(["google.com"], tmp_path).rank("google.com") == 1
    with pytest.raises(RuntimeError, match="popularity list"):
        load_domain_ranks(["google.com"], tmp_path / "empty")


def test_rank_strength_is_ordered() -> None:
    values = [rank_to_strength(r) for r in (1, 1_000, 20_000, 300_000, 1_000_000, None)]
    assert values == sorted(values, reverse=True)
    assert values[0] == 100.0 and values[-1] == config.UNLISTED_DOMAIN_STRENGTH


class _Answer(BaseModel):
    value: int


def _ask(client, **kwargs):
    return generate_structured_json(
        prompt="p", schema=_Answer, model_name="m1", temperature=0, api_key="k", client=client, **kwargs
    )


def test_llm_retries_then_falls_back_on_daily_quota() -> None:
    client = gemini_client(RuntimeError("429 RESOURCE_EXHAUSTED"), _Answer(value=1))
    assert _ask(client)[0].value == 1
    assert client.calls == ["m1", "m1"]

    client = gemini_client(RuntimeError("GenerateRequestsPerDay"), _Answer(value=2))
    used: list[str] = []
    assert _ask(client, fallback_models=["m2"], used_model_out=used)[0].value == 2
    assert used == ["m2"]

    with pytest.raises(GeminiDailyQuotaError):
        _ask(gemini_client(RuntimeError("GenerateRequestsPerDay")))


def test_unit_conversions_count_as_google_tools_in_any_wording() -> None:
    from utils.filters import is_google_native_tool

    for keyword in ("1 inch to mm", "conversion lbs to kilogram", "convert ounces to pounds calculator", "cm to feet"):
        assert is_google_native_tool(keyword), keyword
    for keyword in ("px to rem", "amps to watts", "time to decimal calculator", "feet to linear feet", "jwt decoder"):
        assert not is_google_native_tool(keyword), keyword


def test_audit_key_joins_wordings_of_one_page() -> None:
    from utils.filters import audit_key

    assert audit_key("crossword finder") == audit_key("crossword helper") == audit_key("crossword solver")
    assert audit_key("amp to kilowatt calculator") == audit_key("convert amps to kw")
    assert audit_key("px to rem") != audit_key("rem to px")
    assert audit_key("bingo card maker") == audit_key("bingo card generator")
    assert audit_key("word search generator") != audit_key("word search solver")
    assert audit_key("tire size calculator") != audit_key("tire size comparison")
