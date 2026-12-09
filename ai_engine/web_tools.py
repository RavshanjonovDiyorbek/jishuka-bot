"""SSRF-protected web link/YouTube reader and live web-search intent heuristic."""

from __future__ import annotations

import html
import ipaddress
import logging
import re
import socket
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
    "yangilik",
    "dollar",
    "kurs",
    "narx",
    "bugun",
    "kecha",
    "futbol",
    "hisob",
    "o'yin natija",
    "oyin natija",
    "kim yutdi",
    "qidir",
    "internetdan",
    "googledan",
    "topib ber",
    "nechanchi yil",
    "qancha turadi",
    "weather",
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
