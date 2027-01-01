"""Mine small competitors' sitemaps for tools they built that we have not considered."""

from __future__ import annotations

import gzip
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import requests

import config
from pipeline.volume import load_audited
from utils.cache import DiskCache
from utils.domain_rank import DomainRanks, load_domain_ranks
from utils.filters import (
    extract_root_domain,
    has_stale_year,
    has_tool_word,
    is_support_subdomain,
    matches_blocklist,
)
from utils.storage import atomic_write_json, load_json, upsert_records

_DATE_ARCHIVE_RE = re.compile(r"/(?:19|20)\d{2}/\d{2}/")
_LONG_NUMERIC_ID_RE = re.compile(r"\b\d{4,}\b")
_NON_ENGLISH_STOP_RE = re.compile(
    r"\b(?:en us|dein|deinem|sichere|konto|erstellen|votre|para|como|guia)\b"
)


def collect_sitemap_domains(
    opportunities: list[dict[str, Any]],
    ranks: DomainRanks,
    *,
    industry: str = "all",
    max_domains: int = config.MAX_SITEMAP_DOMAINS,
    skip_roots: set[str] | None = None,
) -> list[dict[str, str]]:
    """Pick small tool sites ranking for real tool searches, shared fairly across industries."""
    queues: dict[str, deque[str]] = defaultdict(deque)
    seen: set[str] = set(skip_roots or ())
    for opp in opportunities:
        ind = str(opp.get("industry") or "general")
        audit = opp.get("audit") or {}
        if industry != "all" and ind != industry:
            continue
        if not audit.get("has_clear_tool_intent") or audit.get("is_navigational"):
            continue
        for row in audit.get("result_classifications") or []:
            domain = str(row.get("domain") or "").strip().lower()
            root = extract_root_domain(domain)
            if not str(row.get("category")).endswith("_tool") or is_support_subdomain(domain) or root in seen:
                continue
            rank = ranks.rank(domain)
            if rank is not None and rank < config.SITEMAP_MIN_DOMAIN_RANK:
                continue
            seen.add(root)
            queues[ind].append(domain)

    selected: list[dict[str, str]] = []
    while queues and len(selected) < max_domains:
        for ind in list(queues):
            selected.append({"domain": queues[ind].popleft(), "industry": ind})
            if not queues[ind]:
                del queues[ind]
            if len(selected) >= max_domains:
                break
    return selected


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
        text = ""
        if status_code == 200:
            # Compressed sitemaps arrive as raw gzip bytes, not as an encoded response.
            is_gzip = resp.content[:2] == b"\x1f\x8b"
            text = gzip.decompress(resp.content).decode("utf-8", "replace") if is_gzip else resp.text
    except (requests.RequestException, OSError, EOFError):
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

    if re.search(r"\.[a-z0-9]{2,5}$", slug):  # images, feeds, downloads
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
    if matches_blocklist(keyword) or has_stale_year(keyword) or not has_tool_word(keyword):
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
        # Big sites split sitemaps by type; the ones named after tools are what we came for.
        ordered = sorted(locs, key=lambda u: not re.search(r"tool|calc|convert|generat|page", u, re.IGNORECASE))
        for child_url in ordered[:max_child_sitemaps]:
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
    workspace: config.Workspace,
    *,
    industry: str = "all",
    max_domains: int = config.MAX_SITEMAP_DOMAINS,
    ranks: DomainRanks | None = None,
    session: requests.Session | None = None,
    delay_sec: float = config.SITEMAP_DELAY_SEC,
) -> dict[str, Any]:
    """Crawl sitemaps of sites not mined before and add their tool keywords."""
    opportunities = load_audited(workspace)
    if ranks is None:
        ranks = load_domain_ranks(
            str(c.get("domain") or "")
            for opp in opportunities
            for c in (opp.get("audit") or {}).get("result_classifications") or []
        )
    existing = load_json(workspace.sitemap_keywords, {})
    mined_before = set(existing.get("domains_mined") or [])
    domains = collect_sitemap_domains(
        opportunities, ranks, industry=industry, max_domains=max_domains, skip_roots=mined_before
    )

    cache = DiskCache(config.CACHE_DIR, namespace="sitemaps")
    http = session or requests.Session()
    seen = {str(opp["keyword"]).strip().lower() for opp in opportunities}
    mined: list[dict[str, Any]] = []
    cache_hits = network_calls = 0

    for entry in domains:
        urls, hits, calls = _mine_domain_urls(
            domain=entry["domain"],
            cache=cache,
            session=http,
            timeout_sec=config.SITEMAP_TIMEOUT_SEC,
            delay_sec=delay_sec,
            max_child_sitemaps=config.MAX_CHILD_SITEMAPS,
        )
        cache_hits += hits
        network_calls += calls
        mined_before.add(extract_root_domain(entry["domain"]))
        domain_hits = 0
        for url in urls:
            keyword = slug_url_to_keyword(url)
            if not keyword or keyword in seen:
                continue
            seen.add(keyword)
            mined.append(
                {
                    "schema_version": config.DATA_SCHEMA_VERSION,
                    "keyword": keyword,
                    "industry": entry["industry"],
                    "source_domain": entry["domain"],
                    "source_url": url,
                }
            )
            domain_hits += 1
            if domain_hits >= config.MAX_KEYWORDS_PER_DOMAIN:
                break
        if len(mined) >= config.MAX_SITEMAP_KEYWORDS:
            break

    merged = upsert_records(
        workspace.sitemap_keywords,
        list_key="keywords",
        new_records=mined,
        expected_schema_version=config.DATA_SCHEMA_VERSION,
    )
    atomic_write_json(
        workspace.sitemap_keywords,
        {
            "schema_version": config.DATA_SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "domains_mined": sorted(mined_before),
            "total_keywords": len(merged),
            "keywords": merged,
        },
    )
    return {
        "domains_checked": len(domains),
        "new_keywords": len(mined),
        "total_keywords": len(merged),
        "cache_hits": cache_hits,
        "network_calls": network_calls,
    }
