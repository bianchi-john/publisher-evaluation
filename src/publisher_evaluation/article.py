"""One article in: from a URL (safe download + trafilatura, as the paper) or from pasted text; the same checks as the
paper's cleaning (English, 100-1,500 words)."""
from __future__ import annotations

import hashlib
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

from . import __version__
from .errors import AppError
from .page_kind import refuse_non_article_text, refuse_site_address
from .urls import normalize_domain, normalize_url

MAX_HTML_BYTES = 8 * 1024 * 1024
MAX_REDIRECTS = 5
MIN_WORDS, MAX_WORDS = 100, 1500
HEADERS = {"User-Agent": f"publisher-evaluation/{__version__} (research tool)", "Accept-Language": "en"}


@dataclass(frozen=True)
class Article:
    article_id: str          # the normalized URL, or user-<hash> for pasted text
    origin: str              # "url" or "user_text"
    url: str | None
    domain: str
    title: str
    text: str


def _public_only(url: str) -> None:
    parts = urlsplit(url)
    if parts.hostname is None:
        raise AppError("INVALID_URL", "URL has no hostname.")
    try:
        records = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80),
                                     type=socket.SOCK_STREAM)
    except OSError as exc:
        raise AppError("NETWORK_ERROR", "The article's host could not be resolved.") from exc
    addresses = {ipaddress.ip_address(r[4][0].split("%", 1)[0]) for r in records}
    if not addresses or any(not a.is_global for a in addresses):
        raise AppError("INVALID_URL", "The URL resolves to a private, local or reserved address.")


def check_text(text: str) -> None:
    """The paper's rules: English and 100-1,500 words (the range the models were trained on)."""
    words = len(text.split())
    if words < MIN_WORDS or words > MAX_WORDS:
        raise AppError("LENGTH_OUT_OF_RANGE", f"The article has {words} words; the models were trained on articles of "
                       f"{MIN_WORDS}-{MAX_WORDS:,} words.", {"words": words})
    from langdetect import DetectorFactory, LangDetectException, detect
    DetectorFactory.seed = 0
    try:
        language = detect(" ".join(text.split()[:400]))
    except LangDetectException as exc:
        raise AppError("NON_ENGLISH", "The language of the article could not be determined.") from exc
    if language != "en":
        raise AppError("NON_ENGLISH", f"The article is in '{language}'; the models read English only.")


def extract(html: bytes, url: str) -> tuple[str, str]:
    """Title and main text with trafilatura in precision mode (the settings of the paper's step 2)."""
    import trafilatura
    raw = html.decode("utf-8", errors="replace")
    text = trafilatura.extract(raw, url=url, favor_precision=True, include_comments=False, include_tables=False,
                               include_images=False, include_links=False, include_formatting=False)
    if not text:
        raise AppError("EXTRACTION_FAILED", "No article text could be extracted from the page.")
    meta = trafilatura.extract_metadata(raw, default_url=url)
    return (meta.title or "") if meta else "", text.strip()


def fetch(raw_url: str, offline: bool = False) -> Article:
    if offline:
        raise AppError("NETWORK_REQUIRED", "Downloading pages is disabled (offline mode).")
    import httpx
    current = normalize_url(raw_url)
    refuse_site_address(current)
    try:
        with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(20.0, connect=10.0), trust_env=False,
                          headers=HEADERS) as client:
            for hop in range(MAX_REDIRECTS + 1):
                _public_only(current)
                with client.stream("GET", current) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location or hop == MAX_REDIRECTS:
                            raise AppError("NETWORK_ERROR", "Too many or empty redirects.")
                        current = normalize_url(urljoin(current, location))
                        refuse_site_address(current)
                        continue
                    if response.status_code >= 400:
                        raise AppError("NETWORK_ERROR", f"The server answered HTTP {response.status_code}.")
                    kind = response.headers.get("content-type", "").lower()
                    if kind and "html" not in kind:
                        raise AppError("EXTRACTION_FAILED", "The page is not HTML.")
                    body = bytearray()
                    for block in response.iter_bytes():
                        body.extend(block)
                        if len(body) > MAX_HTML_BYTES:
                            raise AppError("PAYLOAD_TOO_LARGE", "The page is larger than 8 MiB.")
                    break
    except httpx.HTTPError as exc:
        raise AppError("NETWORK_ERROR", "The page could not be downloaded.") from exc
    title, text = extract(bytes(body), current)
    refuse_non_article_text(current, bytes(body), text)
    check_text(text)
    return Article(current, "url", current, normalize_domain(urlsplit(current).hostname or ""), title, text)


def from_text(title: str, text: str, domain: str) -> Article:
    """Pasted text: the id says it was given by the user, not downloaded."""
    text, title, domain = (text or "").strip(), (title or "").strip(), normalize_domain(domain or "")
    if not domain or "." not in domain:
        raise AppError("INVALID_INPUT", "Give the domain of the outlet that published the text (e.g. example.com).")
    check_text(text)
    digest = hashlib.sha256("\x00".join([domain, title, text]).encode("utf-8")).hexdigest()[:16]
    return Article(f"user-{digest}", "user_text", None, domain, title, text)
