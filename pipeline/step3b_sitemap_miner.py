"""Stage 3b: Crawl indie competitor sitemaps from BUILD SERPs to uncover hidden tools."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

import config
from utils.cache import DiskCache
from utils.filters import has_stale_year, is_skipped_domain, matches_blocklist
from utils.storage import atomic_write_json, merge_industry_records

_DATE_ARCHIVE_RE = re.compile(r"/(?:19|20)\d{2}/\d{2}/")
_LONG_NUMERIC_ID_RE = re.compile(r"\b\d{4,}\b")
_NON_ENGLISH_STOP_RE = re.compile(
    r"\b(?:en us|dein|deinem|sichere|konto|erstellen|votre|para|como|guia)\b"
)


def _normalize_host(domain: str) -> str:
    clean = domain.strip().lower().split(":")[0]
    return clean[4:] if clean.startswith("www.") else clean


def collect_sitemap_candidate_domains(
    opportunities: list[dict[str, Any]],
    *,
    industry: str = "all",
    max_domains: int = config.MAX_SITEMAP_DOMAINS,
    skip_domains: set[str] | frozenset[str] | None = None,
) -> tuple[list[dict[str, str]], int]:
    """Collect up to `max_domains` unique indie domains, shared round-robin across industries."""
    by_industry: dict[str, deque[tuple[str, str]]] = defaultdict(deque)
    seen_per_industry: dict[str, set[str]] = defaultdict(set)
    skipped_count = 0

    for opp in opportunities:
        ind = str(opp.get("industry") or "general")
        if industry != "all" and ind != industry:
            continue
        if opp.get("audit", {}).get("verdict") not in {"BUILD", "CANDIDATE"}:
            continue
        for domain in opp.get("top_domains", []):
            raw_host = str(domain).strip().lower()
            if not raw_host:
                continue
            if is_skipped_domain(raw_host, skip_domains=skip_domains):
                skipped_count += 1
                continue
            root = _normalize_host(raw_host)
            if root in seen_per_industry[ind]:
                continue
            seen_per_industry[ind].add(root)
            by_industry[ind].append((raw_host, root))

    selected: list[dict[str, str]] = []
    picked_roots: set[str] = set()
    industry_keys = list(by_industry.keys())

    while industry_keys and (max_domains <= 0 or len(selected) < max_domains):
        next_keys: list[str] = []
        for ind in industry_keys:
            queue = by_industry[ind]
            picked = False
            while queue:
                raw_host, root = queue.popleft()
                if root in picked_roots:
                    continue
                picked_roots.add(root)
                selected.append({"domain": raw_host, "industry": ind})
                picked = True
                break
            if queue:
                next_keys.append(ind)
            if max_domains > 0 and len(selected) >= max_domains:
                return selected, skipped_count
            if not picked and not queue:
                continue
        industry_keys = next_keys

    return selected, skipped_count


def _fetch_text_cached(
    url: str,
    cache: DiskCache,
    session: requests.Session,
    timeout_sec: int = config.SITEMAP_TIMEOUT_SEC,
    delay_sec: float = config.SITEMAP_DELAY_SEC,
) -> tuple[int, str, bool]:
    """Fetch `url` with MD5 caching and polite delay on cache miss."""
    cached = cache.get(url)
    if isinstance(cached, dict) and "status_code" in cached:
        return int(cached.get("status_code", 0)), str(cached.get("text", "")), True

    try:
        resp = session.get(
            url,
            timeout=timeout_sec,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SEOToolResearchBot/1.0)"},
        )
        status_code = int(resp.status_code)
        text = resp.text if status_code == 200 else ""
    except requests.RequestException:
        status_code = 0
        text = ""

    if status_code != 0 and status_code < 500:
        cache.set(url, {"status_code": status_code, "text": text}, metadata={"url": url})
    if delay_sec > 0:
        time.sleep(delay_sec)
    return status_code, text, False


def parse_sitemap_xml(xml_text: str) -> tuple[bool, list[str]]:
    """Parse sitemap XML, returning `(is_sitemap_index, list_of_loc_urls)`."""
    if not xml_text or not xml_text.strip():
        return False, []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return False, []

    root_name = root.tag.split("}")[-1].lower()
    is_index = root_name == "sitemapindex"

    locs: list[str] = []
    for elem in root.iter():
        tag_name = elem.tag.split("}")[-1].lower()
        if tag_name == "loc" and elem.text:
            url = elem.text.strip()
            if url:
                locs.append(url)
    return is_index, locs


def parse_robots_sitemaps(robots_text: str) -> list[str]:
    """Extract `Sitemap:` URLs from `robots.txt`."""
    if not robots_text:
        return []
    matches = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", robots_text)
    return [m.strip() for m in matches if m.strip()]


def slug_url_to_keyword(url: str) -> str | None:
    """Convert a tool-like URL path slug into a clean keyword, or None if non-tool."""
    parsed = urlparse(url)
    path = parsed.path.strip()
    if not path or path == "/" or "%" in path:
        return None
    if _DATE_ARCHIVE_RE.search(path):
        return None

    segments = [seg for seg in path.strip("/").split("/") if seg]
    if not segments:
        return None

    cleaned_segments = [
        re.sub(r"\.(?:html?|php|aspx?)$", "", seg, flags=re.IGNORECASE).lower()
        for seg in segments
    ]
    if any(seg in config.SITEMAP_NON_TOOL_SLUGS for seg in cleaned_segments):
        return None

    slug = cleaned_segments[-1]
    if not slug or slug.isdigit() or not slug.isascii():
        return None

    keyword = re.sub(r"[-_]+", " ", slug)
    keyword = re.sub(r"\s+", " ", keyword).strip().lower()
    words = keyword.split()
    if len(words) < 2 or len(words) > 7 or len(keyword) < 5:
        return None
    if words[0].isdigit() or all(w.isdigit() for w in words):
        return None
    if _LONG_NUMERIC_ID_RE.search(keyword) or _NON_ENGLISH_STOP_RE.search(keyword):
        return None
    if matches_blocklist(keyword) or has_stale_year(keyword):
        return None
    return keyword


def _mine_domain_urls(
    domain: str,
    cache: DiskCache,
    session: requests.Session,
    timeout_sec: int,
    delay_sec: float,
    max_child_sitemaps: int,
) -> tuple[list[str], int, int]:
    """Fetch `/sitemap.xml` (falling back to `/robots.txt`) and extract URLs."""
    hits = 0
    calls = 0

    sitemap_url = f"https://{domain}/sitemap.xml"
    status, text, cached = _fetch_text_cached(
        sitemap_url, cache=cache, session=session, timeout_sec=timeout_sec, delay_sec=delay_sec
    )
    hits += 1 if cached else 0
    calls += 0 if cached else 1

    is_index, locs = (False, [])
    if status == 200 and text:
        is_index, locs = parse_sitemap_xml(text)

    if not locs:
        robots_url = f"https://{domain}/robots.txt"
        r_status, r_text, r_cached = _fetch_text_cached(
            robots_url, cache=cache, session=session, timeout_sec=timeout_sec, delay_sec=delay_sec
        )
        hits += 1 if r_cached else 0
        calls += 0 if r_cached else 1
        if r_status == 200 and r_text:
            for alt_url in parse_robots_sitemaps(r_text)[:1]:
                a_status, a_text, a_cached = _fetch_text_cached(
                    alt_url, cache=cache, session=session, timeout_sec=timeout_sec, delay_sec=delay_sec
                )
                hits += 1 if a_cached else 0
                calls += 0 if a_cached else 1
                if a_status == 200 and a_text:
                    is_index, locs = parse_sitemap_xml(a_text)
                    break

    if not locs:
        return [], hits, calls

    if is_index:
        page_urls: list[str] = []
        for child_url in locs[:max_child_sitemaps]:
            c_status, c_text, c_cached = _fetch_text_cached(
                child_url, cache=cache, session=session, timeout_sec=timeout_sec, delay_sec=delay_sec
            )
            hits += 1 if c_cached else 0
            calls += 0 if c_cached else 1
            if c_status == 200 and c_text:
                _, child_locs = parse_sitemap_xml(c_text)
                page_urls.extend(child_locs)
        return page_urls, hits, calls

    return locs, hits, calls


def run_sitemap_miner(
    input_path: Path | None = None,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
    industry: str = "all",
    max_domains: int = config.MAX_SITEMAP_DOMAINS,
    max_child_sitemaps: int = config.MAX_CHILD_SITEMAPS,
    max_keywords: int = config.MAX_SITEMAP_KEYWORDS,
    max_per_domain: int = config.MAX_KEYWORDS_PER_DOMAIN,
    session: requests.Session | None = None,
    timeout_sec: int = config.SITEMAP_TIMEOUT_SEC,
    delay_sec: float = config.SITEMAP_DELAY_SEC,
) -> dict[str, Any]:
    """Crawl indie competitor sitemaps from BUILD results and save tool slug keywords."""
    in_file = Path(input_path or config.AUDITED_OPPORTUNITIES_PATH)
    out_file = Path(output_path or config.SITEMAP_KEYWORDS_PATH)
    if not in_file.exists():
        raise FileNotFoundError(
            f"Stage 3 output not found at {in_file}. Run step 3 first."
        )

    data = json.loads(in_file.read_text(encoding="utf-8"))
    opportunities = data.get("opportunities", []) if isinstance(data, dict) else data
    domains, skipped_domains_count = collect_sitemap_candidate_domains(
        opportunities,
        industry=industry,
        max_domains=max_domains,
    )

    cache = DiskCache(Path(cache_dir or config.CACHE_DIR), namespace="sitemaps")
    http = session or requests.Session()

    seen_keywords: set[str] = {
        str(opp.get("keyword") or "").strip().lower()
        for opp in opportunities
        if opp.get("keyword")
    }
    mined_keywords: list[dict[str, Any]] = []
    cache_hits = 0
    network_calls = 0

    for entry in domains:
        domain = entry["domain"]
        ind = entry["industry"]
        urls, d_hits, d_calls = _mine_domain_urls(
            domain=domain,
            cache=cache,
            session=http,
            timeout_sec=timeout_sec,
            delay_sec=delay_sec,
            max_child_sitemaps=max_child_sitemaps,
        )
        cache_hits += d_hits
        network_calls += d_calls

        domain_hits = 0
        for url in urls:
            kw = slug_url_to_keyword(url)
            if not kw or kw in seen_keywords:
                continue
            seen_keywords.add(kw)
            mined_keywords.append(
                {
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "keyword": kw,
                    "industry": ind,
                    "source_domain": domain,
                    "source_url": url,
                }
            )
            domain_hits += 1
            if (max_per_domain > 0 and domain_hits >= max_per_domain) or len(mined_keywords) >= max_keywords:
                break
        if len(mined_keywords) >= max_keywords:
            break

    merged_keywords = merge_industry_records(
        out_file,
        list_key="keywords",
        new_records=mined_keywords,
        industry=industry,
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    payload: dict[str, Any] = {
        "schema_version": config.DATA_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "industry_filter": industry,
        "domains_checked": len(domains),
        "domains_skipped_blocklist": skipped_domains_count,
        "cache_hits": cache_hits,
        "network_calls": network_calls,
        "total_keywords": len(merged_keywords),
        "keywords": merged_keywords,
    }
    atomic_write_json(out_file, payload)
    return payload

