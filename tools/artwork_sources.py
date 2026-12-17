"""Provider-specific matching and acquisition eligibility for catalog entries."""

from dataclasses import dataclass, replace
from html import unescape
from pathlib import Path
import re
from collections.abc import Callable
import unicodedata
from urllib.parse import urlsplit

from tools.album_artwork import ARCHIVE, MUSICBRAINZ, Permission, find_album
from tools.asset_catalog import AssetError, Entry, read_json, valid_text
from tools.asset_http import FetchError, HttpClient, https_host

TMDB_API = "https://api.themoviedb.org/3"
TMDB_CREDIT = "This product uses the TMDB API but is not endorsed or certified by TMDB."
ITUNES_TERMS = "https://performance-partners.apple.com/search-api"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass(frozen=True)
class Candidate:
    status: str
    reason: str
    source: str
    source_url: str | None = None
    image_url: str | None = None
    rights_status: str = "unverified"
    attribution: str | None = None
    license_url: str | None = None
    external_id: int | str | None = None
    provider_diagnostics: tuple[dict[str, str], ...] = ()
    album_metadata: dict | None = None
    provenance: dict | None = None

    def record(self) -> dict:
        details = {
            "status": self.status, "reason": self.reason, "source": self.source,
            "source_url": self.source_url, "rights_status": self.rights_status,
            "attribution": self.attribution, "license_url": self.license_url,
            "external_id": self.external_id,
        }
        if self.provider_diagnostics:
            details["provider_diagnostics"] = list(self.provider_diagnostics)
        if self.album_metadata is not None:
            details["album_metadata"] = self.album_metadata
        if self.image_url:
            details["image_url"] = self.image_url
        if self.provenance is not None:
            details["provenance"] = self.provenance
        return details


def normalized(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKD", value.casefold())
    return "".join(character for character in value if character.isalnum())


def exact(text: object, expected: str | None) -> bool:
    return bool(expected) and normalized(text) == normalized(expected)


def film_title(value: object) -> str:
    if not isinstance(value, str):
        return ""
    # TMDB spells installments such as "Volume 1" as "Vol. 1".
    return normalized(re.sub(r"\bvol\b(?=\W*\d)", "volume", value, flags=re.IGNORECASE))


def rows(data: object) -> list[dict]:
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def matches_year(value: object, year: int | None) -> bool:
    return year is None or (isinstance(value, str) and value[:4] == f"{year:04d}") or (
        type(value) is int and value == year
    )


def public_url(value: object, host: str | None = None) -> str:
    if not isinstance(value, str):
        raise AssetError("Source URL is missing.")
    actual_host = https_host(value)
    parsed = urlsplit(value)
    if (host is not None and actual_host != host) or parsed.query or parsed.fragment:
        raise AssetError("Expected a stable public HTTPS URL on the provider's host.")
    return value


def authorized_sources(path: Path, entries: list[Entry]) -> dict[str, Candidate]:
    data = read_json(path)
    by_id = {entry.id: entry for entry in entries}
    approved = {}
    for identifier, record in data.items():
        if identifier not in by_id or not isinstance(record, dict):
            raise AssetError("Authorized source refers to an unknown catalog item or invalid record.")
        entry = by_id[identifier]
        if entry.category not in {"albums", "anime", "gaming"}:
            raise AssetError("Remote source overrides support albums, anime and gaming only.")
        if (
            record.get("title") != entry.title or record.get("creator") != entry.creator
            or record.get("year") != entry.year or record.get("artwork_type") != entry.artwork_type
            or not valid_text(record.get("attribution"))
            or record.get("verified_match") is not True
        ):
            raise AssetError("Authorized source requires exact catalog metadata, credit and match confirmation.")
        source_url = public_url(record.get("source_url"))
        image_url = public_url(record.get("image_url"))
        license_url = public_url(record.get("permission_url"))
        image_host = https_host(image_url)
        promo_hosts = ("apple.com", "mzstatic.com", "myanimelist.net", "coverartarchive.org", "archive.org")
        if any(image_host == host or image_host.endswith("." + host) for host in promo_hosts):
            raise AssetError("Supply an explicit permission reference and a permitted publisher image.")
        approved[identifier] = Candidate(
            "validated", "Publisher match and permission supplied by the user.", "authorized_publisher",
            source_url, image_url, "user_attested_permission", record["attribution"], license_url,
        )
    return approved


class Sources:
    def __init__(self, http: HttpClient, token: str | None = None, album_permissions: dict[str, Permission] | None = None):
        self.http = http
        self.token = token
        self.album_permissions = album_permissions or {}
        self.tmdb_config: dict | None = None

    @staticmethod
    def offline(entry: Entry) -> Candidate:
        source = entry.preferred_source
        if source == "itunes":
            return Candidate(
                "restricted", "Apple's promotional album art terms do not cover this use.",
                source, ITUNES_TERMS, rights_status="restricted",
            )
        if entry.artwork_type == "specific_scene":
            return Candidate("manual_review", "Supply the exact scene and verify it visually.", source)
        if entry.category in {"anime", "gaming"}:
            return Candidate("manual_review", "Supply artwork with publisher permission.", source)
        return Candidate("pending", "Live provider lookup has not run.", source)

    def resolve(self, entry: Entry) -> Candidate:
        if entry.artwork_type == "specific_scene":
            return self.offline(entry)
        if entry.category == "albums":
            return self.album(entry)
        if entry.preferred_source == "tmdb":
            return self.tmdb(entry)
        if entry.category == "fine_art":
            return self.fine_art(entry)
        if entry.preferred_source == "jikan":
            return self.jikan(entry)
        return self.offline(entry)

    def album(self, entry: Entry) -> Candidate:
        permission = self.album_permissions.get(entry.id)
        try:
            match = find_album(self.http, entry, permission)
        except FetchError as error:
            return Candidate("failed", str(error), "musicbrainz", album_metadata={})
        metadata = match.record()
        source_url = (
            f"{MUSICBRAINZ}/release/{match.release_mbid}/cover-art" if match.release_mbid else metadata["release_group_url"]
        )
        if not match.cover_url:
            return Candidate(
                match.status, match.reason, "musicbrainz", source_url,
                attribution="Release metadata from MusicBrainz.", external_id=match.group_mbid, album_metadata=metadata,
            )
        authorized = permission and permission.release_mbid == match.release_mbid and permission.image_id == match.image_id
        if not authorized:
            return Candidate(
                "manual_review", match.reason, "cover_art_archive", source_url,
                rights_status="permission_unverified", attribution="MusicBrainz and Cover Art Archive; artwork rights unverified.",
                external_id=match.release_mbid, album_metadata=metadata,
            )
        status = "validated" if permission.verified_front else "manual_review"
        return Candidate(
            status, "Matching front cover with permission recorded." if permission.verified_front
            else "Permission recorded. Verify the downloaded front cover visually.",
            "cover_art_archive", source_url, match.cover_url, "user_attested_permission",
            f"{permission.attribution}. Release metadata and image source: MusicBrainz and Cover Art Archive ({ARCHIVE}).",
            permission.permission_url, match.release_mbid, album_metadata=metadata,
        )

    def fine_art(self, entry: Entry, save: Callable[[Candidate], None] | None = None) -> Candidate:
        """Try each approved provider independently and retain the attempt history."""
        providers = {
            "wikimedia_commons": self.commons,
            "art_institute_of_chicago": self.chicago,
        }
        order = (entry.preferred_source, next(name for name in providers if name != entry.preferred_source))
        attempts = []
        outcomes = []
        for name in order:
            try:
                candidate = providers[name](entry)
            except AssetError as error:
                candidate = Candidate("failed", str(error), name)
            attempts.append({
                "provider": name, "stage": "metadata", "status": "matched" if candidate.image_url else candidate.status,
                "reason": candidate.reason,
            })
            if candidate.image_url:
                selected = replace(candidate, provider_diagnostics=tuple(attempts))
                try:
                    if save is not None:
                        save(selected)
                    return selected
                except FetchError as error:
                    attempts.append({"provider": name, "stage": "image", "status": "failed", "reason": str(error)})
                    candidate = Candidate("failed", str(error), name)
            outcomes.append(candidate)
        priority = {"manual_review": 2, "failed": 1, "unavailable": 0}
        selected = max(outcomes, key=lambda candidate: priority[candidate.status])
        return replace(selected, provider_diagnostics=tuple(attempts))

    def itunes(self, entry: Entry) -> Candidate:
        result = self.http.json("https://itunes.apple.com/search", params={
            "term": f"{entry.title} {entry.creator or ''}".strip(), "media": "music",
            "entity": "album", "limit": 20,
        })
        matches = {
            item["collectionId"]: item for item in rows(result.get("results"))
            if type(item.get("collectionId")) is int and item.get("collectionType") == "Album"
            and exact(item.get("collectionName"), entry.title)
            and exact(item.get("artistName"), entry.creator)
            and matches_year(item.get("releaseDate"), entry.year)
            and not item.get("collectionExplicitness") == "cleaned"
        }
        default = self.offline(entry)
        if len(matches) != 1:
            return default
        identifier = next(iter(matches))
        return Candidate(
            "restricted", default.reason, "itunes", f"https://music.apple.com/album/{identifier}",
            rights_status="restricted", license_url=ITUNES_TERMS, external_id=identifier,
        )

    def tmdb(self, entry: Entry) -> Candidate:
        return self.tmdb_images(entry)[0]

    def tmdb_images(self, entry: Entry, limit: int = 1) -> list[Candidate]:
        if not self.token:
            return [Candidate("failed", "Set TMDB_READ_ACCESS_TOKEN in the local .env.", "tmdb")]
        film = entry.creator if entry.category == "cinematic" else entry.title
        if entry.external_id is not None:
            external_id = str(entry.external_id)
            if not re.fullmatch(r"[1-9][0-9]{0,9}", external_id):
                raise AssetError("Invalid TMDB movie identifier in the artwork catalog.")
            try:
                result = self.http.json(f"{TMDB_API}/movie/{external_id}", token=self.token)
            except FetchError as error:
                if error.status != 404:
                    raise
                return [Candidate("unavailable", "TMDB has no movie for the catalog ID.", "tmdb")]
            results = [result]
        else:
            query = {"query": film or entry.search_query, "include_adult": "false", "language": "en-US"}
            if entry.year is not None:
                query["primary_release_year"] = entry.year
            result = self.http.json(f"{TMDB_API}/search/movie", params=query, token=self.token)
            results = rows(result.get("results"))
        title = film_title(film)
        matches = {
            item["id"]: item for item in results
            if type(item.get("id")) is int
            and title and title in {film_title(item.get("title")), film_title(item.get("original_title"))}
            and matches_year(item.get("release_date"), entry.year)
            and (entry.external_id is None or str(item["id"]) == str(entry.external_id))
        }
        if len(matches) != 1:
            if entry.external_id is not None:
                return [Candidate(
                    "manual_review", "TMDB details disagree with the catalog film ID, title or release year.", "tmdb",
                )]
            return [Candidate(
                "manual_review" if matches else "unavailable",
                "Film identity is ambiguous." if matches else "No exact film match was returned.", "tmdb",
            )]
        identifier = next(iter(matches))
        source_url = f"https://www.themoviedb.org/movie/{identifier}"
        kind = "posters" if entry.category == "movies" else "backdrops"
        result = self.http.json(
            f"{TMDB_API}/movie/{identifier}/images", params={"include_image_language": "en,null"},
            token=self.token,
        )
        images = [
            item for item in rows(result.get(kind))
            if isinstance(item.get("file_path"), str)
            and re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png|webp)", item["file_path"])
            and type(item.get("width")) is int and type(item.get("height")) is int
            and item["width"] > 0 and item["height"] > 0
            and ((item["width"] < item["height"]) if kind == "posters" else (item["width"] > item["height"]))
        ]
        if result.get("id", identifier) != identifier:
            raise AssetError("TMDB returned images for a different film.")
        if not images:
            return [Candidate("unavailable", "TMDB returned no suitable images.", "tmdb", source_url)]
        if self.tmdb_config is None:
            self.tmdb_config = self.http.json(f"{TMDB_API}/configuration", token=self.token)
        settings = self.tmdb_config.get("images")
        if not isinstance(settings, dict):
            raise AssetError("TMDB did not return its image configuration.")
        base = public_url(settings.get("secure_base_url"), "image.tmdb.org")
        sizes = settings.get("poster_sizes" if kind == "posters" else "backdrop_sizes")
        if not isinstance(sizes, list):
            raise AssetError("TMDB did not return supported image sizes.")
        sizes = sorted(int(size[1:]) for size in sizes if isinstance(size, str) and re.fullmatch(r"w[0-9]{1,4}", size))
        if not sizes:
            raise AssetError("TMDB did not return a supported bounded image size.")
        ordered = sorted(images, key=lambda item: (
            item.get("iso_639_1") == "en" if kind == "posters" else item.get("iso_639_1") is None,
            item["file_path"] == matches[identifier].get("poster_path" if kind == "posters" else "backdrop_path"),
            item["width"] * item["height"], item["file_path"],
        ), reverse=True)
        candidates = []
        seen = set()
        for selected in ordered:
            path = selected["file_path"]
            if path in seen:
                continue
            seen.add(path)
            target_width = 1080 if kind == "backdrops" else 1000
            size = min(sizes, key=lambda width: (abs(width - min(selected["width"], target_width)), width))
            candidates.append(Candidate(
                "manual_review" if entry.manual_review else "validated",
                "Promotional film backdrop. Review composition and usage before approval."
                if kind == "backdrops" else "Exact film and image type matched.",
                "tmdb", source_url, f"{base.rstrip('/')}/w{size}{path}",
                "tmdb_noncommercial_terms", TMDB_CREDIT, "https://developer.themoviedb.org/docs/faq", identifier,
                provenance={"image_id": path, "release_year": entry.year,
                            "provider_dimensions": [selected["width"], selected["height"]]},
            ))
            if len(candidates) == limit:
                break
        return candidates

    def chicago(self, entry: Entry) -> Candidate:
        source = "art_institute_of_chicago"
        result = self.http.json("https://api.artic.edu/api/v1/artworks/search", params={
            "q": entry.search_query, "limit": 12,
            "fields": "id,title,artist_title,date_start,date_end,is_public_domain,image_id,credit_line",
        })
        matches = [
            item for item in rows(result.get("data"))
            if exact(item.get("title"), entry.title) and exact(item.get("artist_title"), entry.creator)
            and type(item.get("date_start")) is int and type(item.get("date_end")) is int
            and (entry.year is None or item["date_start"] <= entry.year <= item["date_end"])
            and type(item.get("id")) is int
            and (entry.preferred_source != source or entry.external_id is None or str(entry.external_id) == str(item["id"]))
        ]
        eligible = [
            item for item in matches if item.get("is_public_domain") is True
            and isinstance(item.get("image_id"), str) and re.fullmatch(r"[a-fA-F\d-]{36}", item["image_id"])
        ]
        if len(eligible) != 1:
            return Candidate(
                "manual_review" if matches else "unavailable",
                "Museum metadata did not identify one eligible public-domain image." if matches
                else "No exact museum title and artist match was returned.", source,
            )
        item = eligible[0]
        return Candidate(
            "manual_review" if entry.manual_review else "validated",
            "Exact title and artist with museum public-domain metadata.", source,
            f"https://www.artic.edu/artworks/{item['id']}",
            f"https://www.artic.edu/iiif/2/{item['image_id']}/full/843,/0/default.jpg",
            "cc0", f"{entry.creator}, Art Institute of Chicago. {item.get('credit_line') or ''}".strip(),
            "https://creativecommons.org/publicdomain/zero/1.0/", item["id"],
        )

    def commons(self, entry: Entry) -> Candidate:
        source = "wikimedia_commons"
        query = {
            "action": "query", "generator": "search", "gsrsearch": entry.search_query,
            "gsrnamespace": 6, "gsrlimit": 12, "prop": "imageinfo",
            "iiprop": "url|extmetadata|size", "iiurlwidth": 1080, "format": "json",
            "formatversion": 2, "maxlag": 5,
        }
        response = self.http.json("https://commons.wikimedia.org/w/api.php", params=query)
        if "error" in response:
            raise AssetError("Wikimedia Commons reported an API error. Retry later.")
        result = response.get("query") or {}
        eligible = []
        exact_match = False
        if not isinstance(result, dict):
            raise AssetError("Wikimedia Commons returned an invalid search response.")
        for page in rows(result.get("pages")):
            if entry.preferred_source == source and entry.external_id is not None and str(page.get("pageid")) != str(entry.external_id):
                continue
            for image in rows(page.get("imageinfo")):
                metadata = image.get("extmetadata")
                if not isinstance(metadata, dict):
                    continue
                title = metadata_text(metadata, "ObjectName")
                artist = metadata_text(metadata, "Artist")
                date = metadata_text(metadata, "DateTimeOriginal") or metadata_text(metadata, "Inception")
                if not (exact(title, entry.title) and exact(artist, entry.creator) and date and matches_year(date, entry.year)):
                    continue
                exact_match = True
                license_name = metadata_text(metadata, "LicenseShortName")
                if license_name not in {"Public domain", "CC0", "CC0 1.0"}:
                    continue
                supplied_license = metadata_text(metadata, "LicenseUrl")
                if supplied_license and not supplied_license.startswith((
                    "https://creativecommons.org/publicdomain/", "http://creativecommons.org/publicdomain/",
                )):
                    continue
                image_url = image.get("thumburl") or image.get("url")
                try:
                    page_url = public_url(image.get("descriptionurl"), "commons.wikimedia.org")
                    from tools.provider_urls import provider_url
                    image_url = provider_url(image_url, "wikimedia_commons", "thumburl", image=True)
                except AssetError:
                    continue
                cc0 = license_name.startswith("CC0")
                eligible.append(Candidate(
                    "manual_review" if entry.manual_review else "validated",
                    "Exact title and artist with Commons public-domain metadata.", source, page_url,
                    image_url, "cc0" if cc0 else "public_domain", f"{artist}, Wikimedia Commons",
                    "https://creativecommons.org/publicdomain/zero/1.0/" if cc0
                    else "https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia",
                    page.get("pageid"),
                ))
        if len(eligible) == 1:
            return eligible[0]
        return Candidate(
            "manual_review" if exact_match else "unavailable",
            "Commons metadata did not identify one eligible public-domain image." if exact_match
            else "No exact Commons title and artist match was returned.", source,
        )

    def jikan(self, entry: Entry) -> Candidate:
        result = self.http.json("https://api.jikan.moe/v4/anime", params={
            "q": entry.search_query, "limit": 15, "sfw": "true",
        })
        matches = {}
        for item in rows(result.get("data")):
            titles = [item.get("title"), item.get("title_english"), item.get("title_japanese")]
            titles.extend(title.get("title") for title in rows(item.get("titles")))
            identifier = item.get("mal_id")
            aired = item.get("aired")
            start_date = aired.get("from") if isinstance(aired, dict) else None
            if (
                type(identifier) is int and any(exact(title, entry.title) for title in titles)
                and (matches_year(item.get("year"), entry.year) or matches_year(start_date, entry.year))
                and (entry.external_id is None or str(identifier) == str(entry.external_id))
            ):
                matches[identifier] = item
        identifier = next(iter(matches)) if len(matches) == 1 else None
        return Candidate(
            "manual_review", "Metadata is for identification. Obtain permission for the artwork and verify the edition.",
            "jikan", f"https://myanimelist.net/anime/{identifier}" if identifier is not None else None,
            external_id=identifier,
        )


def metadata_text(metadata: dict, name: str) -> str:
    field = metadata.get(name)
    value = field.get("value") if isinstance(field, dict) else None
    return unescape(re.sub(r"<[^>]+>", "", value)).strip() if isinstance(value, str) else ""
