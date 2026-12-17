"""Bounded, HTTPS-only acquisition requests with credential-safe failures."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit

import requests

import config
from tools.asset_catalog import AssetError
from tools.asset_images import atomic_write, read_limited

TMDB_HOST = "api.themoviedb.org"
AIC_HOST = "api.artic.edu"
JIKAN_HOST = "api.jikan.moe"
MUSICBRAINZ_HOST = "musicbrainz.org"
COVER_ART_HOST = "coverartarchive.org"
WIKIMEDIA_HOSTS = {"commons.wikimedia.org", "upload.wikimedia.org", "thumb.wikimedia.org"}
COMMONS_IMAGE_HOSTS = WIKIMEDIA_HOSTS - {"commons.wikimedia.org"}
MIN_REQUEST_INTERVAL = {
    "itunes.apple.com": 3.1,
    "api.jikan.moe": 1.1,
    "api.artic.edu": 1.1,
    "commons.wikimedia.org": 1.1,
    "upload.wikimedia.org": 1.1,
    "thumb.wikimedia.org": 1.1,
    "www.artic.edu": 1.1,
    "collectionapi.metmuseum.org": 0.35,
    "openaccess-api.clevelandart.org": 0.5,
    "images-api.nasa.gov": 0.5,
    MUSICBRAINZ_HOST: 1.1,
    COVER_ART_HOST: 1.1,
    TMDB_HOST: 0.3,
}
RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 30
JSON_MAX_BYTES = 4 * 1024 * 1024
OPEN_METADATA_HOSTS = {"collectionapi.metmuseum.org", "openaccess-api.clevelandart.org", AIC_HOST,
                       "commons.wikimedia.org", "images-api.nasa.gov"}


def https_host(url: str) -> str:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if (
            parsed.scheme != "https" or not host or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None, 443)
            or any(character.isspace() or ord(character) < 32 for character in url) or "\\" in url
            or not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host)
            or host.endswith((".localhost", ".local", ".internal"))
            or re.fullmatch(r"(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*", host)
        ):
            raise ValueError
        return host
    except (ValueError, TypeError, AttributeError):
        raise AssetError("Expected a public HTTPS source URL without credentials.") from None


def retry_delay(value: str | None, attempt: int) -> float:
    if value:
        if value.isdecimal() and len(value) < 12:
            return float(value)
        try:
            date = parsedate_to_datetime(value)
            return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            pass
    return float(2 ** attempt)


def cover_archive_redirect(origin: str, target: str) -> str | None:
    """Allow the documented Cover Art Archive to Internet Archive redirect only."""
    source = urlsplit(origin)
    match = re.fullmatch(
        r"/release(?:-group)?/([0-9a-f-]{36})(?:/(\d+(?:-1200)?\.(?:jpg|jpeg|png|webp)))?/?",
        source.path,
    )
    destination = urlsplit(target)
    host = destination.hostname or ""
    if source.hostname != COVER_ART_HOST or not match or not (
        host == "archive.org" or host.endswith(".archive.org")
    ):
        return None
    if destination.scheme not in {"https", "http"} or destination.query or destination.fragment:
        return None
    item = "mbid-" + match[1]
    filename = f"{item}-{match[2]}" if match[2] else "index.json"
    if not destination.path.endswith(f"/{item}/{filename}"):
        return None
    secure = destination._replace(scheme="https").geturl()
    https_host(secure)
    return secure


def commons_media_redirect(origin: str, target: str) -> str | None:
    source, destination = urlsplit(origin), urlsplit(target)
    if source.hostname not in COMMONS_IMAGE_HOSTS or destination.hostname not in COMMONS_IMAGE_HOSTS:
        return None
    # The thumbnail service can canonicalize the delivery hostname for the same rendition.
    if source.path != destination.path or not source.path.startswith("/wikipedia/commons/"):
        return None
    from tools.provider_urls import provider_url
    return provider_url(target, "wikimedia_commons", "image redirect", image=True)


class FetchError(AssetError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ResponseTooLarge(FetchError):
    """The response exceeded the caller's transfer limit."""


class CommonsAPIError(FetchError):
    def __init__(self, error: object):
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        self.code = code if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,60}", code) else "unknown"
        detail = {
            "maxlag": "replica lag exceeded the requested limit",
            "ratelimited": "request rate limit reached",
            "timeout": "search timed out",
            "badcontinue": "invalid continuation cursor",
            "invalidtitle": "invalid file title",
            "badvalue": "unsupported parameter value",
        }.get(self.code, "server rejected the Action API request")
        lag = error.get("lag")
        if self.code == "maxlag" and type(lag) in (int, float) and 0 <= lag <= 3600:
            detail += f" ({lag:.1f} seconds reported)"
        super().__init__(f"Commons Action API {self.code}: {detail}.")


class HttpClient:
    def __init__(self, session: requests.Session, *, metadata_cache: Path | None = None):
        self.session = session
        self.metadata_cache = metadata_cache
        contact = os.environ.get("CADRE_ARTWORK_CONTACT_EMAIL", "").strip()
        if contact and not re.fullmatch(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", contact):
            raise AssetError("CADRE_ARTWORK_CONTACT_EMAIL must be a valid contact email.")
        self.contact_email = contact
        self.next_request: dict[str, float] = {}
        self.disabled: dict[str, FetchError] = {}

    def get(self, url: str, limit: int, *, params: dict | None = None, token: str | None = None,
            accept: str = "*/*") -> bytes:
        host = https_host(url)
        origin = url
        if token and host != TMDB_HOST:
            raise FetchError("TMDB credentials are only supported on the official API host.")
        if host in self.disabled:
            previous = self.disabled[host]
            raise FetchError(f"Skipped for this run. {previous}", previous.status)
        client = "CADRE-35/1.0"
        user_agent = f"{client} (personal artwork setup) Requests/{requests.__version__}"
        headers = {"User-Agent": user_agent, "Accept": accept}
        if host == MUSICBRAINZ_HOST:
            if not self.contact_email:
                raise FetchError("Set CADRE_ARTWORK_CONTACT_EMAIL for MusicBrainz requests.")
            headers["User-Agent"] = f"{client} ({self.contact_email}) Requests/{requests.__version__}"
        if self.contact_email:
            if host in WIKIMEDIA_HOSTS:
                headers["User-Agent"] = f"{client} ({self.contact_email}) Requests/{requests.__version__}"
            elif host in {AIC_HOST, "www.artic.edu"}:
                headers["AIC-User-Agent"] = f"{client} ({self.contact_email})"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        redirects = 0
        retries = min(1, config.MAX_RETRIES) if host == JIKAN_HOST else config.MAX_RETRIES
        for attempt in range(retries + 1):
            try:
                while True:
                    if host in self.disabled:
                        previous = self.disabled[host]
                        raise FetchError(f"Skipped for this run. {previous}", previous.status)
                    pause = self.next_request.get(host, 0.0) - time.monotonic()
                    if pause > 0:
                        time.sleep(pause)
                    interval = MIN_REQUEST_INTERVAL[COVER_ART_HOST] if urlsplit(origin).hostname == COVER_ART_HOST else MIN_REQUEST_INTERVAL.get(host, 0.3)
                    self.next_request[host] = time.monotonic() + interval
                    with self.session.get(
                        url, params=params, headers=headers, timeout=config.REQUEST_TIMEOUT_SECONDS,
                        stream=True, allow_redirects=False, auth=lambda request: request,
                    ) as response:
                        code = response.status_code
                        if code in {301, 302, 303, 307, 308}:
                            target = urljoin(url, response.headers.get("Location", ""))
                            redirects += 1
                            if token or redirects > 3:
                                raise FetchError(f"{host} returned an unsupported redirect.")
                            if urlsplit(origin).hostname == COVER_ART_HOST and host == COVER_ART_HOST and urlsplit(target).hostname == host:
                                if urlsplit(target).path.rstrip("/") != urlsplit(origin).path.rstrip("/"):
                                    raise FetchError(f"{host} returned a redirect to a different archive item.")
                            elif urlsplit(target).hostname != host or urlsplit(origin).hostname == COVER_ART_HOST:
                                target = commons_media_redirect(origin, target) or cover_archive_redirect(origin, target)
                                if target is None:
                                    raise FetchError(f"{host} returned an unsupported redirect.")
                            host = https_host(target)
                            url, params = target, None
                            continue
                        if code == 200:
                            body = self._read(response, limit)
                            api_error = None
                            if host == "commons.wikimedia.org" and accept == "application/json":
                                try:
                                    document = json.loads(body)
                                except (UnicodeError, ValueError):
                                    document = None
                                if isinstance(document, dict) and "error" in document:
                                    api_error = CommonsAPIError(document["error"])
                            if api_error is None:
                                return body
                            if api_error.code not in {"maxlag", "ratelimited"}:
                                raise api_error
                            delay = max(5, retry_delay(response.headers.get("Retry-After"), attempt))
                            if attempt == retries or delay > MAX_RETRY_WAIT:
                                self.disabled[host] = api_error
                                raise api_error
                        elif code not in RETRYABLE:
                            error = FetchError(f"{host} returned HTTP {code}.", code)
                            if code in {401, 403} and (
                                token or host in WIKIMEDIA_HOSTS or host in {AIC_HOST, "www.artic.edu", JIKAN_HOST, MUSICBRAINZ_HOST, COVER_ART_HOST}
                            ):
                                self.disabled[host] = error
                            raise error
                        else:
                            delay = retry_delay(response.headers.get("Retry-After"), attempt)
                            reason = "with a cooldown beyond this run's retry limit" if delay > MAX_RETRY_WAIT else "after bounded retries"
                            error = FetchError(f"{host} returned HTTP {code} {reason}.", code)
                            if attempt == retries or delay > MAX_RETRY_WAIT:
                                if code in {429, 503} or host == JIKAN_HOST:
                                    self.disabled[host] = error
                                raise error
                    time.sleep(delay)
                    break
            except requests.exceptions.SSLError:
                error = FetchError(f"{host} TLS verification failed.")
                self.disabled[host] = error
                raise error from None
            except requests.exceptions.ConnectionError as error:
                # Requests wraps urllib3's DNS error inside a connection error.
                cause = error.args[0] if error.args else None
                reason = getattr(cause, "reason", None)
                if type(reason).__name__ == "NameResolutionError":
                    failure = FetchError(f"{host} could not be resolved. Check DNS and retry.")
                    self.disabled[host] = failure
                    raise failure from None
                if attempt == retries:
                    failure = FetchError(f"{host} could not be reached after bounded retries.")
                    self.disabled[host] = failure
                    raise failure from None
                time.sleep(retry_delay(None, attempt))
            except (requests.exceptions.Timeout, requests.exceptions.ChunkedEncodingError):
                if attempt == retries:
                    failure = FetchError(f"{host} timed out or interrupted the transfer.")
                    if host == JIKAN_HOST:
                        self.disabled[host] = failure
                    raise failure from None
                time.sleep(retry_delay(None, attempt))
            except requests.exceptions.RequestException:
                raise FetchError(f"{host} request failed.") from None
        raise AssertionError("Request loop exhausted")

    @staticmethod
    def _read(response: requests.Response, limit: int) -> bytes:
        declared = response.headers.get("Content-Length", "")
        if declared.isdecimal() and (len(declared) > 12 or int(declared) > limit):
            raise ResponseTooLarge("The server response exceeded the configured size limit.")
        body = bytearray()
        started = time.monotonic()
        for block in response.iter_content(chunk_size=64 * 1024):
            if len(body) + len(block) > limit:
                raise ResponseTooLarge("The server response exceeded the configured size limit.")
            if time.monotonic() - started > config.REQUEST_TIMEOUT_SECONDS:
                raise requests.exceptions.Timeout
            body.extend(block)
        return bytes(body)

    def json(self, url: str, *, params: dict | None = None, token: str | None = None) -> dict:
        cache_path = None
        if self.metadata_cache is not None and not token and https_host(url) in OPEN_METADATA_HOSTS:
            key = sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
            cache_path = self.metadata_cache / f"{key}.json"
            try:
                if time.time() - cache_path.stat().st_mtime < 24 * 3600:
                    cached = json.loads(read_limited(cache_path, JSON_MAX_BYTES))
                    if isinstance(cached, dict):
                        return cached
            except (OSError, ValueError):
                pass
        try:
            payload = self.get(url, JSON_MAX_BYTES, params=params, token=token, accept="application/json")
            data = json.loads(payload)
        except (UnicodeError, json.JSONDecodeError):
            raise FetchError("The provider did not return valid JSON.") from None
        if not isinstance(data, dict):
            raise FetchError("The provider did not return a JSON object.")
        if cache_path is not None and "error" not in data and "errors" not in data:
            atomic_write(cache_path, payload)
        return data
