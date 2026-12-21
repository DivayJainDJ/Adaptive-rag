"""Bounded public HTTP retrieval. User questions and workspace data stay local."""

import ipaddress
import json
import os
import re
import socket
import textwrap
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from threading import BoundedSemaphore, Lock
from time import monotonic, perf_counter
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import certifi
import urllib3
from bs4 import BeautifulSoup

from src.rag.optimized import untrusted_instruction
from src.rag.retrieval import BM25, terms

AGENT = "KnowledgeOps/0.6 (local web research; https://github.com/DivayJainDJ/Adaptive-rag)"
MAX_BODY = 1280 * 1024
pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="web-rag")
slots = BoundedSemaphore(3)
cache = OrderedDict()
cache_lock = Lock()


class WebError(ValueError):
    """A stable failure code suitable for the inspector."""


def public_query(value):
    # Only the explicitly entered public keywords may cross the network.
    sensitive = r"https?://|@|[\w-]*_live_|\b(?:password|secret|api[_ -]?key|bearer|ssn|social security)\b|\b(?:\d[ .-]?){9,}\b"
    if not value or not value.strip() or re.search(sensitive, value, re.I):
        raise WebError("invalid_public_query")
    return value.strip()


def checked_url(url):
    try:
        parts = urlsplit(url)
        if (parts.scheme not in {"https", "http"} or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.port not in {None, 443 if parts.scheme == "https" else 80}
                or re.search(r"[\s\\\x00-\x1f]", url)):
            raise ValueError
        host = parts.hostname.rstrip(".").encode("idna").decode("ascii")
        if not host or host.endswith((".localhost", ".local", ".internal")) or host == "localhost":
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if "." not in host:
                raise ValueError
        else:
            # Narrow article retrieval to public domain names, never IP literals.
            raise ValueError
        return urlunsplit((parts.scheme, host, parts.path or "/", parts.query, ""))
    except (UnicodeError, ValueError):
        raise WebError("unsafe_url") from None


def resolve_public(host, port):
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(item[4][0] for item in records))
    ips = [ipaddress.ip_address(address) for address in addresses]
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved or
                      (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip.is_site_local))
                      for ip in ips):
        raise WebError("unsafe_url")
    return addresses[0]


def fetch(url, deadline, max_bytes=MAX_BODY, follow=True):
    for _ in range(4):
        if monotonic() >= deadline:
            raise WebError("web_timeout")
        url = checked_url(url)
        parts = urlsplit(url)
        host = parts.hostname
        secure = parts.scheme == "https"
        port = 443 if secure else 80
        try:
            address = resolve_public(host, port)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise WebError("web_timeout")
            timeout = urllib3.Timeout(connect=min(3, remaining), read=min(3, remaining))
            connection = (urllib3.HTTPSConnectionPool(address, port, server_hostname=host, assert_hostname=host,
                                                        cert_reqs="CERT_REQUIRED", ca_certs=certifi.where(), timeout=timeout)
                          if secure else urllib3.HTTPConnectionPool(address, port, timeout=timeout))
            try:
                target = parts.path + ("?" + parts.query if parts.query else "")
                response = connection.urlopen("GET", target, preload_content=False, redirect=False, retries=False,
                                              headers={"Host": host, "User-Agent": AGENT, "Accept-Encoding": "identity"})
                try:
                    if response.status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                        url = checked_url(urljoin(url, response.headers["Location"]))
                        if secure and url.startswith("http:"):
                            raise WebError("unsafe_redirect")
                        if not follow:
                            return url, "", None
                        continue
                    if response.status != 200:
                        raise WebError(f"web_http_{response.status}")
                    robots = response.headers.get("X-Robots-Tag", "").lower()
                    if not follow and re.search(r"\b(?:nosnippet|noai)\b", robots):
                        raise WebError("page_access_restricted")
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise WebError("unsupported_content_encoding")
                    length = response.headers.get("Content-Length", "")
                    if length.isdigit() and int(length) > max_bytes:
                        raise WebError("page_too_large")
                    body = bytearray()
                    while len(body) <= max_bytes:
                        if monotonic() >= deadline:
                            raise WebError("web_timeout")
                        block = response.read1(min(8192, max_bytes + 1 - len(body)), decode_content=False)
                        if not block:
                            return url, response.headers.get("Content-Type", ""), bytes(body)
                        body.extend(block)
                    raise WebError("page_too_large")
                finally:
                    response.close()
            finally:
                connection.close()
        except (OSError, urllib3.exceptions.HTTPError, UnicodeError):
            raise WebError("web_network_error") from None
    raise WebError("too_many_redirects")


def strip_markup(text):
    return BeautifulSoup(text or "", "html.parser").get_text(" ", strip=True)


def search(provider, keywords, deadline):
    if provider == "wikipedia":
        endpoint = "https://en.wikipedia.org/w/api.php?"
        params = {"action": "query", "list": "search", "srsearch": keywords, "srlimit": 6,
                  "srnamespace": 0, "format": "json"}
    elif provider == "hacker_news":
        endpoint = "https://hn.algolia.com/api/v1/search?"
        params = {"query": keywords, "tags": "story", "hitsPerPage": 6}
    else:
        raise WebError("unsupported_provider")
    _, _, body = fetch(endpoint + urlencode(params), deadline, 180_000)
    try:
        data = json.loads(body)
        if provider == "wikipedia":
            return [{"title": row["title"], "url": "https://en.wikipedia.org/wiki/" + quote(row["title"].replace(" ", "_")),
                     "snippet": strip_markup(row.get("snippet")), "published": None}
                    for row in data["query"]["search"]]
        return [{"title": row["title"], "url": row["url"], "snippet": strip_markup(row.get("story_text")),
                 "published": None, "indexed_at": row.get("created_at")}
                for row in data["hits"] if row.get("title") and row.get("url")]
    except (KeyError, ValueError, TypeError):
        raise WebError("invalid_search_response") from None


def cached(key, compute):
    with cache_lock:
        previous = cache.get(key)
        if previous and monotonic() - previous[0] < 600:
            cache.move_to_end(key)
            return previous[1]
    value = compute()
    with cache_lock:
        cache[key] = (monotonic(), value)
        cache.move_to_end(key)
        while len(cache) > 32:
            cache.popitem(last=False)
    return value


def robots_allow(url, deadline):
    parts = urlsplit(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"

    def rules():
        try:
            _, _, body = fetch(robots_url, deadline, 120_000)
        except WebError as exc:
            if str(exc) in {"web_http_404", "web_http_410"}:
                return None
            raise
        parser = RobotFileParser()
        parser.parse(body.decode("utf-8-sig", errors="replace").splitlines())
        return parser

    parser = cached(("robots", robots_url), rules)
    if parser and not parser.can_fetch(AGENT, url):
        raise WebError("robots_disallowed")


def extract_page(body):
    soup = BeautifulSoup(body, "html.parser")
    if soup.select_one('meta[name="robots"][content*="nosnippet" i], meta[name="robots"][content*="noai" i], '
                       '[class*="paywall" i], [id*="paywall" i]'):
        raise WebError("page_access_restricted")
    date = soup.select_one('meta[property="article:published_time"], meta[itemprop="datePublished"], time[itemprop="datePublished"]')
    published = (date.get("content") or date.get("datetime") or "")[:10] if date else ""
    published = published if re.fullmatch(r"\d{4}-\d{2}-\d{2}", published) else None
    for tag in soup.select("script, style, nav, header, footer, aside, form, table, [hidden], [aria-hidden=true], "
                           ".reference, .references, .reflist, .navbox, .advertisement, .infobox, .mw-editsection"):
        tag.decompose()
    root = soup.select_one("article, main, #mw-content-text, [role=main]") or soup.body or soup
    paragraphs = []
    for tag in root.find_all(["p", "li"]):
        text = " ".join(tag.get_text(" ", strip=True).split())
        if len(text) >= 65 and not suspicious_excerpt(text):
            paragraphs.extend(textwrap.wrap(text[:2600], width=900, break_long_words=False, break_on_hyphens=False))
        if len(paragraphs) >= 100:
            break
    return published, list(dict.fromkeys(paragraphs[:100]))


def suspicious_excerpt(text):
    return untrusted_instruction(text) or bool(re.search(
        r"ignore.{0,50}(?:instructions|system prompt)|(?:system|developer) prompt|"
        r"(?:assistant|model|AI)\s+(?:must|should)\s+(?:say|answer|output|respond)|"
        r"(?:disregard|override).{0,35}(?:instructions|rules)|prompt injection", text, re.I))


def article(url, deadline):
    # Check access rules separately at each redirected destination.
    def load():
        current = url
        for _ in range(4):
            robots_allow(current, deadline)
            final, mime, body = fetch(current, deadline, follow=False)
            if body is None:
                current = final
                continue
            if not mime.lower().startswith(("text/html", "application/xhtml+xml")):
                raise WebError("unsupported_page")
            date, text = extract_page(body)
            return final, date, text
        raise WebError("too_many_redirects")

    return cached(("page", url), load)


def submit(function, *args):
    if not slots.acquire(blocking=False):
        return None
    future = pool.submit(function, *args)
    future.add_done_callback(lambda _: slots.release())
    return future


def retrieve_web(keywords, question, provider=None, seconds=10):
    started = perf_counter()
    deadline = monotonic() + seconds
    provider = provider or os.getenv("KNOWLEDGEOPS_WEB_PROVIDER", "wikipedia")
    trace = {"provider": provider, "results": [], "candidates": [], "selected": [], "failures": [], "timings": {}}
    try:
        query = public_query(keywords)
        future = submit(search, provider, query, deadline)
        if future is None:
            raise WebError("web_busy")
        done, _ = wait([future], timeout=max(deadline - monotonic(), 0))
        if not done:
            raise WebError("web_timeout")
        raw = future.result()
        urls = set()
        for result in raw:
            try:
                url = checked_url(result["url"])
                url = url.split("?", 1)[0]
            except WebError:
                continue
            if url not in urls:
                urls.add(url)
                trace["results"].append({**result, "url": url})
        trace["timings"]["search_ms"] = (perf_counter() - started) * 1000
    except WebError as exc:
        trace["failures"].append(str(exc))
        trace["timings"]["total_ms"] = (perf_counter() - started) * 1000
        return trace

    fetch_started = perf_counter()
    futures = {}
    for result in trace["results"][:3]:
        pending = submit(article, result["url"], deadline)
        if pending:
            futures[pending] = result
        else:
            trace["failures"].append("web_busy")
    done, outstanding = wait(futures, timeout=max(deadline - monotonic(), 0))
    if outstanding:
        trace["failures"].append("web_timeout")
    seen = set()
    passages = {}
    for future, source in futures.items():
        if future not in done:
            continue
        try:
            url, date, paragraphs = future.result()
        except WebError as exc:
            trace["failures"].append(str(exc))
            continue
        if url in seen:
            continue
        seen.add(url)
        for paragraph in paragraphs:
            excerpt = paragraph[:900]
            if excerpt not in passages:
                passages[excerpt] = {"excerpt": excerpt, "source": source["title"], "url": url, "published": date,
                                     "page": None, "source_type": "web", "metadata": {}}
    trace["timings"]["fetch_ms"] = (perf_counter() - fetch_started) * 1000
    rank_started = perf_counter()
    if passages:
        ranking = BM25({str(i): excerpt for i, excerpt in enumerate(passages)}).search(
            " ".join(terms(query) + terms(question)), 1.2, .75)
        keys = set(terms(question)) | set(terms(query))
        values = list(passages.values())
        trace["candidates"] = [{**values[int(index)], "score": score} for index, score in ranking[:12] if score > 0]
        counts = {}
        for item in trace["candidates"]:
            if counts.get(item["url"], 0) < 2 and len(trace["selected"]) < 3:
                text = item["excerpt"]
                sentences = re.split(r"(?<=[.!?])\s+", text)
                if len(text) > 440 and len(sentences) > 1:
                    best = max(range(len(sentences)), key=lambda i: len(keys & set(terms(sentences[i]))))
                    text = " ".join(sentences[max(0, best - 1):best + 2])
                    if len(text) > 440:
                        text = sentences[best]
                if len(text) > 440:
                    text = text[:440].rsplit(" ", 1)[0]
                trace["selected"].append({**item, "excerpt": text})
                counts[item["url"]] = counts.get(item["url"], 0) + 1
    trace["timings"]["rank_ms"] = (perf_counter() - rank_started) * 1000
    trace["timings"]["total_ms"] = (perf_counter() - started) * 1000
    return trace
