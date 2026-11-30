"""URL identity (from the Publisher Reliability Tool, Apache-2.0): one spelling per article URL."""
from __future__ import annotations

import re
from urllib.parse import unquote_plus, urlsplit, urlunsplit

import idna  # a dependency of httpx

from .errors import AppError

TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "homepageposition"}
BAD_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")


def normalize_url(raw_url: str) -> str:
    """Reduce a URL to the one spelling used as this article's identity.

    Two links to the same article must collapse to the same string, or the workspace
    would store duplicate predictions for one page. Normalization therefore lowercases
    the scheme and host, applies IDNA so an internationalized domain has one ASCII
    form, drops a redundant default port, supplies the root path, and removes campaign
    and tracking parameters that never change which article is addressed.

    Everything else is preserved deliberately: path case, trailing slash, remaining
    query order and duplicates can all be significant to the origin server, so the
    function refuses to guess. Invalid, non-HTTP, credential-bearing, and non-DNS URLs
    are rejected rather than repaired.
    """

    if not isinstance(raw_url, str):
        raise AppError("INVALID_URL", "URL must be a string.")
    value = raw_url.strip()
    if not value or len(value.encode("utf-8")) > 8192:
        raise AppError("INVALID_URL", "URL is empty or exceeds 8,192 bytes.")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise AppError("INVALID_URL", "URL contains control characters.")
    if BAD_PERCENT.search(value):
        raise AppError("INVALID_URL", "URL contains malformed percent encoding.")

    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError as exc:
        raise AppError("INVALID_URL", "URL syntax is invalid.") from exc
    if parts.scheme.lower() not in {"http", "https"}:
        raise AppError("INVALID_URL", "URL scheme must be HTTP or HTTPS.")
    if not parts.hostname or parts.username is not None or parts.password is not None:
        raise AppError("INVALID_URL", "URL must have a DNS hostname and no user info.")

    try:
        hostname = idna.encode(parts.hostname, uts46=True, transitional=False).decode("ascii").lower()
    except (UnicodeError, ValueError) as exc:
        raise AppError("INVALID_URL", "URL hostname is invalid.") from exc
    if "." not in hostname and hostname != "localhost":
        raise AppError("INVALID_URL", "URL must use a DNS hostname.")

    default_port = (parts.scheme.lower() == "http" and port == 80) or (
        parts.scheme.lower() == "https" and port == 443
    )
    netloc = hostname if port is None or default_port else f"{hostname}:{port}"
    path = parts.path or "/"

    retained: list[str] = []
    for component in parts.query.split("&") if parts.query else []:
        encoded_key = component.split("=", 1)[0]
        try:
            key = unquote_plus(encoded_key).lower()
        except UnicodeDecodeError as exc:
            raise AppError("INVALID_URL", "URL query encoding is invalid.") from exc
        if key.startswith("utm_") or key in TRACKING_KEYS:
            continue
        retained.append(component)

    return urlunsplit(
        (parts.scheme.lower(), netloc, path, "&".join(retained), "")
    )


def normalize_domain(value: str) -> str:
    """The outlet's domain from a domain or a URL: lowercase, no scheme, path, port or leading "www."."""
    d = (value or "").strip().lower()
    d = re.sub(r"^[a-z]+://", "", d).split("/")[0].split(":")[0]
    return d[4:] if d.startswith("www.") else d
