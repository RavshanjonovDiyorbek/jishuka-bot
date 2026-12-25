"""SSRF-protected web link/YouTube reader and live web-search intent heuristic."""

from __future__ import annotations

import html
import ipaddress
import logging
import re
import socket
import xml.etree.ElementTree as ET
from urllib.parse import quote, urljoin, urlparse

import httpx

logger = logging.getLogger("jishuka-web")

URL_PATTERN = re.compile(r"https?://[^\s<>\"']+")

_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>", re.IGNORECASE | re.DOTALL)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_META_DESC_RE = re.compile(
    r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']',
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")

_SEARCH_KEYWORDS: tuple[str, ...] = (
    "ob-havo",
    "ob havo",
    "bugungi ob-havo",
    "bugungi ob havo",
    "yangilik",
    "bugungi yangilik",
    "so'nggi yangilik",
    "songgi yangilik",
    "dollar",
    "valyuta",
    "kurs",
    "kursi",
    "narx",
    "narxi",
    "futbol",
    "o'yin natija",
    "oyin natija",
    "kechagi o'yin",
    "kechagi natija",
    "hisob necha",
    "hisob qanday",
    "kim yutdi",
    "qidir",
    "internetdan",
    "googledan",
    "google dan",
    "topib ber",
    "nechanchi yil",
    "qancha turadi",
    "hozirgi narx",
    "weather",
    "latest news",
    "exchange rate",
    "news",
    "price",
    "score",
)


def extract_urls(text: str) -> list[str]:
    """Extract clean HTTP/HTTPS URLs from user text."""
    urls: list[str] = []
    for raw in URL_PATTERN.findall(text):
        cleaned = raw.rstrip(".,;:!?)]}>\"'")
        if cleaned and cleaned not in urls:
            urls.append(cleaned)
    return urls


def is_safe_url(url: str) -> bool:
    """Validate HTTP(S) URL and ensure every resolved IP is globally routable (SSRF guard)."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith((".local", ".internal", ".localhost")):
        return False

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    if not infos:
        return False

    for family, _, _, _, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            return False
        ip_str = sockaddr[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if (
            not ip.is_global
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


def _is_youtube_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


def _clean_html_text(raw_html: str, max_chars: int) -> tuple[str, str]:
    title_match = _TITLE_RE.search(raw_html)
    title = html.unescape(_TAG_RE.sub(" ", title_match.group(1))) if title_match else ""
    title = _SPACE_RE.sub(" ", title).strip()

    meta_match = _META_DESC_RE.search(raw_html)
    meta_desc = html.unescape(meta_match.group(1)).strip() if meta_match else ""

    stripped = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    text = html.unescape(_TAG_RE.sub(" ", stripped))
    text = _SPACE_RE.sub(" ", text).strip()
    if meta_desc and meta_desc not in text[:300]:
        text = f"{meta_desc} — {text}"
    return title, text[:max_chars]


def fetch_url_context(url: str, max_chars: int = 3500) -> str | None:
    """Safely fetch a public URL (including YouTube oEmbed) for Gemini context, blocking private IPs."""
    if not is_safe_url(url):
        logger.warning("Blocked unsafe URL (SSRF check): %s", url)
        return None

    try:
        with httpx.Client(
            timeout=httpx.Timeout(connect=3.5, read=8.0, write=5.0, pool=3.5),
            follow_redirects=False,
            headers={"User-Agent": "Mozilla/5.0 (compatible; JishukaBot/1.0)"},
        ) as client:
            yt_meta = ""
            if _is_youtube_url(url):
                try:
                    oembed_url = f"https://www.youtube.com/oembed?url={quote(url, safe='')}&format=json"
                    if is_safe_url(oembed_url):
                        o_resp = client.get(oembed_url)
                        if o_resp.status_code == 200:
                            odata = o_resp.json()
                            yt_title = str(odata.get("title") or "").strip()
                            yt_author = str(odata.get("author_name") or "").strip()
                            if yt_title:
                                yt_meta = f"YouTube Video: {yt_title} (Kanal: {yt_author})"
                except Exception as err:
                    logger.debug("YouTube oEmbed failed: %s", err)

            current_url = url
            resp: httpx.Response | None = None
            for _ in range(4):
                if not is_safe_url(current_url):
                    return yt_meta or None
                resp = client.get(current_url)
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("location", "").strip()
                    if not loc:
                        break
                    current_url = urljoin(current_url, loc)
                    continue
                break

            if resp is None or resp.status_code >= 400:
                return yt_meta or None

            ctype = resp.headers.get("content-type", "").lower()
            raw_bytes = resp.content[:256000]
            body = raw_bytes.decode("utf-8", errors="ignore")

            if "text/html" in ctype or "<html" in body[:500].lower():
                title, snippet = _clean_html_text(body, max_chars=max_chars)
                meta_match = _META_DESC_RE.search(body)
                meta_desc = html.unescape(meta_match.group(1)).strip() if meta_match else ""
                if yt_meta:
                    extra = f"\nTavsif: {meta_desc[:600]}" if meta_desc else ""
                    return f"Havola ({url}) — {yt_meta}{extra}"
                title_part = f" — Sarlavha: {title}" if title else ""
                return f"Havola ({url}){title_part}\nMazmuni: {snippet}"

            if "text/plain" in ctype or "application/json" in ctype:
                clean = _SPACE_RE.sub(" ", body).strip()[:max_chars]
                return f"Havola ({url})\nMazmuni: {clean}"

            return yt_meta or f"Havola ({url}) turi: {ctype or 'noma-lum'}"
    except Exception as err:
        logger.warning("fetch_url_context failed for %s: %s", url, err)
        return None


def needs_web_search(text: str) -> bool:
    """Detect whether the user prompt asks for live/current web information."""
    lowered = text.lower().strip()
    if not lowered:
        return False
    return any(kw in lowered for kw in _SEARCH_KEYWORDS)


_AI_NEWS_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    (
        "Google & Antigravity",
        "https://news.google.com/rss/search?q=Google+Gemini+OR+%22Google+Antigravity%22+OR+DeepMind+when:2d&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "Google AI Blog",
        "https://blog.google/technology/ai/rss/",
    ),
    (
        "Global AI",
        "https://news.google.com/rss/search?q=OpenAI+OR+Anthropic+OR+Claude+OR+%22AI+agent%22+OR+LLM+when:2d&hl=en-US&gl=US&ceid=US:en",
    ),
)


def _clean_rss_snippet(raw_desc: str, max_chars: int = 220) -> str:
    if not raw_desc:
        return ""
    unescaped = html.unescape(raw_desc)
    stripped = _TAG_RE.sub(" ", unescaped)
    cleaned = _SPACE_RE.sub(" ", html.unescape(stripped)).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    return cleaned


def _parse_rss_items(xml_text: str, section: str, max_items: int = 6) -> list[dict[str, str]]:
    """Parse RSS XML <item> elements safely into structured headline dicts with short snippets."""
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as err:
        logger.warning("RSS parse error (%s): %s", section, err)
        return []

    items: list[dict[str, str]] = []
    for elem in root.findall(".//item"):
        title = (elem.findtext("title") or "").strip()
        if not title:
            continue
        clean_title = _SPACE_RE.sub(" ", html.unescape(title)).strip()
        pub_date = (elem.findtext("pubDate") or "").strip()[:25]
        link = (elem.findtext("link") or "").strip()
        source_el = elem.find("source")
        source = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        snippet = _clean_rss_snippet(elem.findtext("description") or "")
        if snippet and snippet.lower().startswith(clean_title[:36].lower()):
            snippet = ""
        items.append(
            {
                "section": section,
                "title": clean_title,
                "snippet": snippet,
                "pub_date": pub_date,
                "source": source,
                "link": link,
            }
        )
        if len(items) >= max_items:
            break
    return items


def headline_dedup_key(item: dict[str, str]) -> str:
    """Return a stable normalized key for deduplicating RSS headlines across days."""
    title = _SPACE_RE.sub(" ", str(item.get("title") or "").lower()).strip()
    return title[:56]


def filter_fresh_headlines(
    headlines: list[dict[str, str]],
    seen_keys: set[str],
) -> list[dict[str, str]]:
    """Drop headlines whose normalized title prefix was already posted recently."""
    if not seen_keys:
        return list(headlines)
    fresh = [item for item in headlines if headline_dedup_key(item) not in seen_keys]
    return fresh


def fetch_daily_ai_news_headlines(max_per_feed: int = 6) -> list[dict[str, str]]:
    """Fetch fresh Google, Antigravity & global AI headlines from free public RSS feeds."""
    collected: list[dict[str, str]] = []
    seen_prefixes: set[str] = set()
    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(connect=4.0, read=10.0, write=4.0, pool=4.0),
            headers={"User-Agent": "Mozilla/5.0 (compatible; JishukaNewsBot/1.0)"},
        ) as client:
            for section, feed_url in _AI_NEWS_RSS_FEEDS:
                try:
                    resp = client.get(feed_url)
                    if resp.status_code != 200:
                        logger.warning("RSS fetch HTTP %s (%s)", resp.status_code, section)
                        continue
                    for item in _parse_rss_items(resp.text, section, max_items=max_per_feed):
                        prefix = item["title"][:48].lower()
                        if prefix in seen_prefixes:
                            continue
                        seen_prefixes.add(prefix)
                        collected.append(item)
                except Exception as err:
                    logger.warning("RSS fetch failed (%s): %s", section, err)
    except Exception as err:
        logger.warning("fetch_daily_ai_news_headlines client error: %s", err)
    return collected
