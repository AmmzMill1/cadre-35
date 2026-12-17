"""Regression coverage for album identities, front covers and rights gates."""

from dataclasses import replace
from io import BytesIO
import json
from unittest.mock import MagicMock, Mock

from PIL import Image
import pytest
import requests

import config
from tools.album_artwork import ARCHIVE, MUSICBRAINZ, Permission, read_permissions
from tools.artwork_manifest import Manifest
from tools.artwork_sources import Sources
from tools.asset_catalog import AssetError, load_catalog
from tools.asset_http import FetchError, HttpClient, ResponseTooLarge
from tools.download_artwork import acquire

GROUP = "aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa"
ORIGINAL = "bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb"
DELUXE = "cccccccc-cccc-4ccc-accc-cccccccccccc"
IMAGE_ID = "123456789"


@pytest.fixture
def album():
    catalog = load_catalog(config.ARTWORK_CATALOG_PATH)
    return next(entry for entry in catalog if entry.id == "albums_frank_ocean_blonde")


def artist_credit(name):
    return [{"name": name, "artist": {"name": name}}]


def archive_front(release=ORIGINAL, identifier=IMAGE_ID, **override):
    return {
        "approved": True, "front": True, "back": False, "types": ["Front"], "id": identifier,
        "image": f"http://coverartarchive.org/release/{release}/{identifier}.png",
        **override,
    }


def album_http(*, canonical_release=ORIGINAL, group_images=None, release_images=None):
    http = Mock()
    group = {
        "id": GROUP, "title": "Blonde", "artist-credit": artist_credit("Frank Ocean"),
        "primary-type": "Album", "first-release-date": "2016-08-20",
    }
    original = {
        "id": ORIGINAL, "title": "Blonde", "artist-credit": artist_credit("Frank Ocean"),
        "release-group": {"id": GROUP}, "status": "Official", "date": "2016-08-20",
    }
    deluxe = dict(original, id=DELUXE, date="2017-01-06", disambiguation="deluxe")

    def lookup(url, **kwargs):
        if url == f"{MUSICBRAINZ}/ws/2/release-group":
            return {"release-groups": [dict(group, **{"artist-credit": artist_credit("Other Artist")}), group]}
        if url == f"{MUSICBRAINZ}/ws/2/release":
            return {"releases": [deluxe, original]}
        if url == f"{ARCHIVE}/release-group/{GROUP}":
            return {"release": f"{MUSICBRAINZ}/release/{canonical_release}",
                    "images": group_images if group_images is not None else [archive_front(canonical_release)]}
        if url == f"{ARCHIVE}/release/{ORIGINAL}":
            return {"images": release_images if release_images is not None else [archive_front()]}
        raise AssertionError(f"Unexpected lookup {url}")

    http.json.side_effect = lookup
    return http


def permission(verified_front=False):
    return Permission(ORIGINAL, IMAGE_ID, "https://label.example/permissions", "Example artwork credit", verified_front)


def png_bytes():
    payload = BytesIO()
    with Image.new("RGB", (800, 800), "navy") as image:
        image.save(payload, format="PNG")
    return payload.getvalue()


def test_album_catalog_keeps_all_50_and_year_is_derived_when_missing(album):
    entries = load_catalog(config.ARTWORK_CATALOG_PATH)
    assert len([entry for entry in entries if entry.category == "albums"]) == 50
    assert album.year is None
    http = album_http()
    candidate = Sources(http).resolve(album)
    assert candidate.status == "manual_review"
    assert candidate.rights_status == "permission_unverified" and candidate.image_url is None
    assert candidate.album_metadata["release_group_mbid"] == GROUP
    assert candidate.album_metadata["release_mbid"] == ORIGINAL
    assert candidate.album_metadata["cover_url"] == f"{ARCHIVE}/release/{ORIGINAL}/{IMAGE_ID}.png"
    assert 'releasegroup:"Blonde" AND artist:"Frank Ocean"' in http.json.call_args_list[0].kwargs["params"]["query"]
    assert "date:[2016 TO 2016-12-31]" in http.json.call_args_list[1].kwargs["params"]["query"]
    http.get.assert_not_called()


def test_known_album_year_is_required_in_search_and_result(album):
    http = album_http()
    candidate = Sources(http).resolve(replace(album, year=2017))
    assert candidate.status == "manual_review" and candidate.album_metadata["release_group_mbid"] is None
    assert "firstreleasedate:[2017 TO 2017-12-31]" in http.json.call_args.kwargs["params"]["query"]
    assert http.json.call_count == 1


def test_canonical_reissue_falls_back_to_original_and_ignores_back_cover(album):
    back = archive_front(identifier="321", front=False, back=True, types=["Back"])
    booklet = archive_front(identifier="654", types=["Front", "Booklet"])
    http = album_http(canonical_release=DELUXE, release_images=[back, booklet, archive_front()])
    candidate = Sources(http).resolve(album)
    assert candidate.album_metadata["release_mbid"] == ORIGINAL
    assert candidate.album_metadata["image_id"] == IMAGE_ID
    assert candidate.album_metadata["release_date"] == "2016-08-20"
    assert http.json.call_args.args[0] == f"{ARCHIVE}/release/{ORIGINAL}"
    http.get.assert_not_called()


def test_ambiguous_fronts_do_not_select_a_guess(album):
    images = [archive_front(), archive_front(identifier="777")]
    candidate = Sources(album_http(group_images=images, release_images=images)).resolve(album)
    assert candidate.album_metadata["release_group_mbid"] == GROUP
    assert candidate.album_metadata["image_id"] is None and candidate.image_url is None


def test_old_itunes_restriction_does_not_skip_new_album_lookup(tmp_path, album):
    manifest = Manifest(tmp_path, tmp_path / "assets/manifest.json", [album])
    manifest.update(album, status="restricted", source="itunes", external_id=123)
    http = album_http()
    acquire(manifest, [album], Sources(http), {})
    assert manifest.records[album.id]["status"] == "manual_review"
    assert manifest.records[album.id]["source"] == "cover_art_archive"
    assert manifest.records[album.id].get("local_path") is None
    assert "[Archive front]" in manifest.render_report()
    http.get.assert_not_called()


@pytest.mark.parametrize("verified_front, expected", [(False, "manual_review"), (True, "validated")])
def test_permission_for_exact_archive_image_stages_or_stores(tmp_path, album, verified_front, expected):
    http = album_http()
    http.get.return_value = png_bytes()
    manifest = Manifest(tmp_path, tmp_path / "assets/manifest.json", [album])
    sources = Sources(http, album_permissions={album.id: permission(verified_front)})
    acquire(manifest, [album], sources, {})
    record = manifest.records[album.id]
    assert record["status"] == expected and record["rights_status"] == "user_attested_permission"
    assert record["license_url"] == "https://label.example/permissions"
    assert record["album_metadata"]["image_id"] == IMAGE_ID
    assert ("artwork_review" if expected == "manual_review" else "artwork") in record["local_path"].split("/")
    assert record["width"] == record["height"] == 800 and record["sha256"]
    http.get.assert_called_once_with(f"{ARCHIVE}/release/{ORIGINAL}/{IMAGE_ID}.png", config.ARTWORK_INPUT_MAX_BYTES)


@pytest.mark.parametrize("field,value", [("release_mbid", DELUXE), ("image_id", "777")])
def test_wrong_edition_or_image_permission_never_downloads(tmp_path, album, field, value):
    http = album_http()
    manifest = Manifest(tmp_path, tmp_path / "assets/manifest.json", [album])
    sources = Sources(http, album_permissions={album.id: replace(permission(True), **{field: value})})
    acquire(manifest, [album], sources, {})
    assert manifest.records[album.id]["status"] == "manual_review"
    assert not manifest.records[album.id].get("local_path")
    http.get.assert_not_called()


def test_oversized_authorized_original_uses_only_matching_1200_variant(tmp_path, album):
    thumbnail = f"{ARCHIVE}/release/{ORIGINAL}/{IMAGE_ID}-1200.jpg"
    http = album_http(release_images=[archive_front(thumbnails={"1200": thumbnail})])
    http.get.side_effect = [ResponseTooLarge("The server response exceeded the configured size limit."), png_bytes()]
    manifest = Manifest(tmp_path, tmp_path / "assets/manifest.json", [album])
    acquire(manifest, [album], Sources(http, album_permissions={album.id: permission(True)}), {})
    record = manifest.records[album.id]
    assert record["status"] == "validated"
    assert record["album_metadata"]["downloaded_url"] == thumbnail
    assert http.get.call_args.args[0] == thumbnail


def test_permission_file_requires_rights_evidence_not_archive_metadata(tmp_path, album):
    path = tmp_path / "permissions.json"
    record = {
        "release_mbid": ORIGINAL, "image_id": IMAGE_ID, "permission_url": f"{ARCHIVE}/release/{ORIGINAL}",
        "attribution": "Example artwork credit", "verified_front": True, "permit_local_display": True,
    }
    path.write_text(json.dumps({album.id: record}), encoding="utf-8")
    with pytest.raises(AssetError, match="separate license"):
        read_permissions(path, [album])


def response(code, *, body=b"{}", location=None):
    context = MagicMock()
    context.__enter__.return_value.status_code = code
    context.__enter__.return_value.headers = {"Location": location} if location else {}
    context.__enter__.return_value.iter_content.return_value = [body]
    return context


def test_musicbrainz_requires_contact_and_paces_requests(monkeypatch):
    monkeypatch.delenv("CADRE_ARTWORK_CONTACT_EMAIL", raising=False)
    session = Mock(spec=requests.Session)
    with pytest.raises(FetchError, match="CADRE_ARTWORK_CONTACT_EMAIL"):
        HttpClient(session).json(f"{MUSICBRAINZ}/ws/2/release-group")
    session.get.assert_not_called()
    monkeypatch.setenv("CADRE_ARTWORK_CONTACT_EMAIL", "operator@example.test")
    monkeypatch.setattr("tools.asset_http.time.monotonic", lambda: 10.0)
    sleep = Mock()
    monkeypatch.setattr("tools.asset_http.time.sleep", sleep)
    session.get.side_effect = [response(200), response(200)]
    http = HttpClient(session)
    http.json(f"{MUSICBRAINZ}/ws/2/release-group")
    http.json(f"{MUSICBRAINZ}/ws/2/release")
    assert sleep.call_args.args[0] >= 1
    assert "operator@example.test" in session.get.call_args.kwargs["headers"]["User-Agent"]


def test_caa_follows_same_cover_redirect_over_https_without_contact_or_token(monkeypatch):
    monkeypatch.setenv("CADRE_ARTWORK_CONTACT_EMAIL", "operator@example.test")
    path = f"/download/mbid-{ORIGINAL}/mbid-{ORIGINAL}-{IMAGE_ID}.png"
    session = Mock(spec=requests.Session)
    session.get.side_effect = [response(307, location=f"http://archive.org{path}"), response(200, body=b"png")]
    result = HttpClient(session).get(f"{ARCHIVE}/release/{ORIGINAL}/{IMAGE_ID}.png", 100)
    assert result == b"png"
    assert session.get.call_args.args == (f"https://archive.org{path}",)
    headers = session.get.call_args.kwargs["headers"]
    assert "Authorization" not in headers and "operator@example.test" not in headers["User-Agent"]


@pytest.mark.parametrize("host,image_id", [("unrelated.example", IMAGE_ID), ("archive.org", "777")])
def test_caa_blocks_unrelated_redirects(host, image_id):
    path = f"/download/mbid-{ORIGINAL}/mbid-{ORIGINAL}-{image_id}.png"
    session = Mock(spec=requests.Session)
    session.get.return_value = response(307, location=f"https://{host}{path}")
    with pytest.raises(FetchError, match="unsupported redirect"):
        HttpClient(session).get(f"{ARCHIVE}/release/{ORIGINAL}/{IMAGE_ID}.png", 100)
    assert session.get.call_count == 1
