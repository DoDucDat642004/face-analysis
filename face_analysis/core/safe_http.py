"""SSRF-safe, size-bounded HTTP image fetcher for public demo URLs."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

import requests

MAX_IMAGE_DOWNLOAD_BYTES = 10 * 1024 * 1024


def validate_public_http_url(url: str) -> str:
    """Validate http(s) URL and reject loopback, private, link-local, or reserved targets."""
    raw = (url or "").strip()
    parts = urlsplit(raw)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError(f"Unsupported URL scheme or missing host: {url!r}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Credentials in image URLs are not permitted.")

    host = parts.hostname.strip().lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError(f"Localhost/mDNS image URLs are blocked: {host}")

    try:
        addr_infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve host {host!r}") from exc

    if not addr_infos:
        raise ValueError(f"No DNS records resolved for {host!r}")

    for info in addr_infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Non-public IP address blocked for URL host {host!r}: {ip_str}")

    return raw


def fetch_safe_image_bytes(
    url: str,
    *,
    timeout: int = 10,
    max_bytes: int = MAX_IMAGE_DOWNLOAD_BYTES,
) -> bytes:
    """Fetch image bytes from a validated public URL without following redirects and with a byte cap."""
    validated_url = validate_public_http_url(url)
    headers = {"User-Agent": "DetectFace-ImageLoader/1.0"}
    with requests.get(validated_url, headers=headers, timeout=timeout, stream=True, allow_redirects=False) as response:
        if 300 <= response.status_code < 400:
            raise ValueError("Redirects are disabled for external image URLs.")
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if "image" not in content_type.lower():
            raise ValueError(f"URL did not return an image (Content-Type: {content_type})")

        buf = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(f"Image exceeds {max_bytes} byte download limit.")
    if not buf:
        raise ValueError("Downloaded image payload is empty.")
    return bytes(buf)
