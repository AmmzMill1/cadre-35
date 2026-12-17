"""Find original album front-cover candidates without inferring image rights."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from tools.asset_catalog import AssetError, Entry, read_json, valid_text
from tools.asset_http import FetchError, HttpClient, https_host

MUSICBRAINZ = "https://musicbrainz.org"
ARCHIVE = "https://coverartarchive.org"
MBID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z")
IMAGE_ID = re.compile(r"[0-9]{1,24}\Z")
EDITION = re.compile(r"\b(?:deluxe|expanded|reissue|remaster(?:ed)?|anniversary|bootleg|clean)\b", re.I)


@dataclass(frozen=True)
class Permission:
    release_mbid: str
    image_id: str
    permission_url: str
    attribution: str
    verified_front: bool


def read_permissions(path: Path, entries: list[Entry]) -> dict[str, Permission]:
    album_ids = {entry.id for entry in entries if entry.category == "albums"}
    permissions = {}
    for identifier, record in read_json(path).items():
        if identifier not in album_ids or not isinstance(record, dict):
            raise AssetError("Cover permissions must be keyed by album catalog ID.")
        url = record.get("permission_url")
        if (
            not valid_mbid(record.get("release_mbid")) or not valid_image_id(record.get("image_id"))
            or not valid_text(record.get("attribution")) or not valid_text(url)
            or record.get("permit_local_display") is not True or type(record.get("verified_front")) is not bool
        ):
            raise AssetError(f"Incomplete cover permission for {identifier}.")
        host = https_host(url)
        parsed = urlsplit(url)
        if parsed.query or parsed.fragment or host in {"musicbrainz.org", "coverartarchive.org"}:
            raise AssetError(f"Supply a separate license or rights-holder permission link for {identifier}.")
        permissions[identifier] = Permission(
            record["release_mbid"], record["image_id"], url, record["attribution"], record["verified_front"],
        )
    return permissions


def valid_mbid(value: object) -> bool:
    return isinstance(value, str) and MBID.fullmatch(value) is not None


def valid_image_id(value: object) -> bool:
    return isinstance(value, str) and IMAGE_ID.fullmatch(value) is not None


def normalized(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(char for char in unicodedata.normalize("NFKD", value.casefold()) if char.isalnum())


def objects(value: object) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def matches_album(item: dict, entry: Entry) -> bool:
    credits = objects(item.get("artist-credit"))
    credit = "".join(
        f"{part.get('name') or ''}{part.get('joinphrase') or ''}" for part in credits
    )
    artist = credits[0].get("artist") if len(credits) == 1 else None
    artist_name = artist.get("name") if isinstance(artist, dict) else None
    return normalized(item.get("title")) == normalized(entry.title) and normalized(entry.creator) in {
        normalized(credit), normalized(artist_name),
    }


def documented_date(value: object) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}(?:-\d{2}(?:-\d{2})?)?", value):
        return None
    try:
        date.fromisoformat({4: f"{value}-01-01", 7: f"{value}-01"}.get(len(value), value))
    except ValueError:
        return None
    return value


def quoted(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def year_range(year: int) -> str:
    return f"[{year:04d} TO {year:04d}-12-31]"


def front_images(data: dict, release: str) -> list[tuple[str, str, str | None]]:
    covers = {}
    for image in objects(data.get("images")):
        identifier = image.get("id")
        types = image.get("types")
        if (
            not valid_image_id(identifier) or image.get("approved") is not True or image.get("front") is not True
            or image.get("back") is True or types != ["Front"]
        ):
            continue
        url = image.get("image")
        if not isinstance(url, str):
            continue
        expected = re.fullmatch(
            rf"https?://coverartarchive\.org/release/{release}/{identifier}\.(jpg|jpeg|png|webp)",
            url,
        )
        if expected:
            thumbnails = image.get("thumbnails")
            preview = thumbnails.get("1200") if isinstance(thumbnails, dict) else None
            fallback = None
            if isinstance(preview, str) and re.fullmatch(
                rf"https?://coverartarchive\.org/release/{release}/{identifier}-1200\.jpg", preview,
            ):
                fallback = f"{ARCHIVE}/release/{release}/{identifier}-1200.jpg"
            covers[identifier] = (identifier, f"{ARCHIVE}/release/{release}/{identifier}.{expected[1]}", fallback)
    return list(covers.values())


@dataclass(frozen=True)
class AlbumDiscovery:
    status: str
    reason: str
    group_mbid: str | None = None
    first_release: str | None = None
    release_mbid: str | None = None
    release_date: str | None = None
    image_id: str | None = None
    cover_url: str | None = None
    thumbnail_url: str | None = None

    def record(self) -> dict:
        return {
            "release_group_mbid": self.group_mbid,
            "release_group_url": f"{MUSICBRAINZ}/release-group/{self.group_mbid}" if self.group_mbid else None,
            "first_release_date": self.first_release, "release_mbid": self.release_mbid,
            "release_date": self.release_date, "image_id": self.image_id, "cover_url": self.cover_url,
            "thumbnail_url": self.thumbnail_url,
        }


def find_album(http: HttpClient, entry: Entry, permission: Permission | None = None) -> AlbumDiscovery:
    if not entry.creator:
        return AlbumDiscovery("manual_review", "An album artist is required for an exact match.")
    album = quoted(entry.title)
    artist = quoted(entry.creator)
    group_query = f"releasegroup:{album} AND artist:{artist} AND primarytype:album"
    if entry.year is not None:
        group_query += f" AND firstreleasedate:{year_range(entry.year)}"
    groups = http.json(f"{MUSICBRAINZ}/ws/2/release-group", params={"query": group_query, "limit": 25, "fmt": "json"})
    matches = {
        group["id"]: group for group in objects(groups.get("release-groups"))
        if valid_mbid(group.get("id")) and matches_album(group, entry) and group.get("primary-type") == "Album"
        and group.get("secondary-types") in (None, [], ["Mixtape/Street"])
        and documented_date(group.get("first-release-date"))
        and (entry.year is None or group["first-release-date"][:4] == f"{entry.year:04d}")
    }
    if len(matches) != 1:
        return AlbumDiscovery("manual_review", "MusicBrainz did not return a unique exact title, artist and original release match.")
    group, details = next(iter(matches.items()))
    first = details["first-release-date"]
    query = (
        f"release:{album} AND artist:{artist} AND rgid:{group} "
        f"AND date:{year_range(int(first[:4]))} AND status:official"
    )
    try:
        release_data = http.json(f"{MUSICBRAINZ}/ws/2/release", params={"query": query, "limit": 30, "fmt": "json"})
        originals = {}
        for release in objects(release_data.get("releases")):
            release_group = release.get("release-group")
            release_date = documented_date(release.get("date"))
            if (
                valid_mbid(release.get("id")) and matches_album(release, entry)
                and release.get("status") == "Official" and isinstance(release_group, dict)
                and release_group.get("id") == group and release_date and release_date.startswith(first)
                and not EDITION.search(str(release.get("disambiguation") or ""))
            ):
                originals[release["id"]] = release_date
        if not originals:
            return AlbumDiscovery("manual_review", "No official original-period release could be verified.", group, first)
        earliest = min(originals.values())
        originals = {release: issued for release, issued in originals.items() if issued == earliest}
        if permission:
            if permission.release_mbid not in originals:
                return AlbumDiscovery("manual_review", "The permitted release did not match the earliest verified official edition.", group, first)
            search_order = [permission.release_mbid]
        else:
            canonical = archive_metadata(http, f"{ARCHIVE}/release-group/{group}")
            link = canonical.get("release")
            canonical_release = re.fullmatch(
                rf"{MUSICBRAINZ}/release/([0-9a-f-]{{36}})/?", link if isinstance(link, str) else "",
            )
            if canonical_release and canonical_release[1] in originals:
                release = canonical_release[1]
                images = front_images(canonical, release)
                if len(images) == 1:
                    return AlbumDiscovery("manual_review", "Original-period front located. Verify usage permission.", group, first,
                                          release, originals[release], *images[0])
            search_order = sorted(originals)[:3]
        for release in search_order:
            data = archive_metadata(http, f"{ARCHIVE}/release/{release}")
            images = front_images(data, release)
            if permission:
                images = [image for image in images if image[0] == permission.image_id]
            if len(images) == 1:
                return AlbumDiscovery(
                    "manual_review", "Original-period front located. Verify usage permission.",
                    group, first, release, originals[release], *images[0],
                )
        return AlbumDiscovery(
            "manual_review", "No unique approved front for the original period was verified in the bounded archive lookup.",
            group, first,
        )
    except FetchError as error:
        return AlbumDiscovery("failed", str(error), group, first)


def archive_metadata(http: HttpClient, url: str) -> dict:
    try:
        return http.json(url)
    except FetchError as error:
        if error.status == 404:
            return {}
        raise
