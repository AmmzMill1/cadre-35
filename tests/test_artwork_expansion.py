"""Offline provider, resumability and extreme-proportion coverage regressions."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import requests

import config
from src.artwork_inventory import Inventory
from src.artwork_manager import ArtworkManager, ArtworkTarget, PreparationUnavailable
from tools.artwork_coverage import band, measure_coverage
from tools.artwork_manifest import Manifest, discovered_entry
from tools.artwork_sources import Candidate, Sources
from tools.asset_catalog import AssetError, load_catalog, read_json
from tools.asset_http import CommonsAPIError, FetchError, HttpClient
from tools.collection_sources import (CC0, MET, MET_SEARCH, ProviderDiagnostics, chicago_iiif_base,
                                      cleveland_record, commons_record, met, met_record, nasa_record)
from tools.download_artwork import main, store_candidate
from tools.expand_artwork import run_jobs
from test_artwork_runtime import synthetic
from test_asset_preparation import image_bytes, response
from tools.provider_urls import ProviderURLRejected, provider_url
from tools.review_expansion import apply_review, export_review


def met_payload(identifier=12):
    return {
        "objectID": identifier, "title": "An authentic painting", "artistDisplayName": "An artist",
        "objectDate": "1873–74", "classification": "Paintings", "isPublicDomain": True,
        "objectURL": f"https://www.metmuseum.org/art/collection/search/{identifier}",
        "primaryImage": "https://images.metmuseum.org/CRDImages/ep/original/example.jpg",
        "primaryImageSmall": "https://images.metmuseum.org/CRDImages/ep/web-large/example.jpg",
    }


def test_met_checks_exact_id_open_access_and_image_host():
    item = met_payload()
    entry, candidate = met_record(item, 12)
    assert entry.title == item["title"] and entry.creator == "An artist"
    assert candidate.license_url == CC0 and candidate.provenance["creation_date"] == "1873–74"
    assert met_record(item, 13) is None
    assert met_record({**item, "isPublicDomain": "true"}, 12) is None


def test_cleveland_requires_image_license_and_accession():
    image = "https://openaccess-cdn.clevelandart.org/1900.1/1900.1_web.jpg"
    row = {"id": 15, "title": "Water", "type": "Painting", "share_license_status": "CC0",
           "url": "https://clevelandart.org/art/1900.1",
           "accession_number": "1900.1", "creators": [{"description": "A painter"}],
           "images": {"web": {"url": image}, "full": {"width": "2100", "height": "900"}}}
    entry, candidate = cleveland_record(row)
    assert entry.creator == "A painter" and candidate.provenance["provider_dimensions"] == [2100, 900]
    assert cleveland_record({**row, "share_license_status": "Copyrighted"}) is None
    assert cleveland_record({**row, "accession_number": "1900.2"}) is None


def commons_page(license_name="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/"):
    return {"pageid": 30, "ns": 6, "title": "File:Mountain panorama.jpg", "imageinfo": [{
        "mime": "image/jpeg", "descriptionurl": "https://commons.wikimedia.org/wiki/File:Mountain_panorama.jpg",
        "url": "https://upload.wikimedia.org/a/b/Mountain_panorama.jpg", "width": 3600, "height": 1200,
        "extmetadata": {key: {"value": value} for key, value in {
            "Artist": "<b>A photographer</b>", "LicenseShortName": license_name, "LicenseUrl": license_url,
        }.items()},
    }]}


def test_commons_preserves_title_author_license_and_panorama():
    page = commons_page()
    entry, candidate = commons_record(page, "landscape", "mountain")
    assert entry.title == "Mountain panorama" and entry.creator == "A photographer"
    assert candidate.rights_status == "cc_by" and "Resized" in candidate.attribution
    assert candidate.provenance["provider_dimensions"] == [3600, 1200]
    assert commons_record(commons_page("CC BY-SA 4.0"), "landscape", "mountain") is None
    assert commons_record(commons_page("CC BY 4.0", CC0), "landscape", "mountain") is None
    page["imageinfo"][0]["descriptionurl"] = "https://commons.wikimedia.org/wiki/File:Different.jpg"
    assert commons_record(page, "landscape", "mountain") is None


def test_nasa_reviews_asset_identity_and_third_party_credit():
    photo = {"nasa_id": "as11", "media_type": "image", "title": "Moon surface", "photographer": "NASA", "center": "JSC"}
    url = "https://images-assets.nasa.gov/image/as11/as11~medium.jpg"
    http = Mock()
    http.json.return_value = {"collection": {"items": [
        {"href": "https://images-assets.nasa.gov/image/another/another~medium.jpg"}, {"href": url},
    ]}}
    _, staged = nasa_record({"data": [photo]}, http)
    assert staged.image_url == url and staged.status == "validated"
    assert staged.rights_status == "nasa_informational_use"
    http.reset_mock()
    _, review = nasa_record({"data": [{**photo, "secondary_creator": "Third party"}]}, http)
    assert review.image_url is None and review.status == "manual_review"
    http.json.assert_not_called()


def test_apollo_provenance_and_restriction():
    photo = {"nasa_id": "as08-12-2193", "media_type": "image", "title": "Lunar surface", "center": "JSC"}
    url = "https://images-assets.nasa.gov/image/as08-12-2193/as08-12-2193~medium.jpg"
    client = Mock()
    client.json.return_value = {"collection": {"items": [{"href": url}]}}
    _, candidate = nasa_record({"data": [photo]}, client)
    assert candidate.status == "validated"
    assert "Apollo" in candidate.provenance["rights_evidence"]
    client.reset_mock()
    _, restricted = nasa_record({"data": [{**photo, "description": "Copyright held by publisher"}]}, client)
    assert restricted.status == "manual_review" and restricted.image_url is None
    client.json.assert_not_called()


def test_met_search_migrates_from_retired_path(monkeypatch):
    monkeypatch.setattr("tools.collection_sources.MET_ARTISTS", ("An artist",))
    http = Mock()
    def get(url, **kwargs):
        if url == f"{MET}/search":
            raise FetchError("HTTP 410", 410)
        return {"objectIDs": [12]} if url == MET_SEARCH else met_payload()
    http.json.side_effect = get
    assert len(list(met(http, 1))) == 1
    assert http.json.call_args_list[0].args == (MET_SEARCH,)
    assert http.json.call_args_list[1].args == (f"{MET}/objects/12",)


@pytest.mark.parametrize("url", [
    "http://thumb.wikimedia.org/a", "https://thumb.wikimedia.org.evil.example/a",
    "https://thumb.wikimedia.org@127.0.0.1/a", "https://127.1/a",
    "https://thumb.wikimedia.org:444/a", "https://thumb.wikimedia.org/a?token=hidden",
    "https://thumb.wikimedia.org/a?utm_source=commons&redirect=evil", "https://thumb.wikimedia.org/a#fragment",
])
def test_collection_url_rejects_unsafe_image_urls(url):
    with pytest.raises(ProviderURLRejected, match="thumburl") as error:
        provider_url(url, "wikimedia_commons", "thumburl", image=True)
    assert "hidden" not in str(error.value)


def test_commons_official_thumbnail_tracking_and_redirect(monkeypatch):
    monkeypatch.setattr("tools.asset_http.time.sleep", lambda seconds: None)
    path = "/wikipedia/commons/thumb/a/b/Mountain.jpg/1920px-Mountain.jpg"
    old, new = f"https://upload.wikimedia.org{path}", f"https://thumb.wikimedia.org{path}"
    assert provider_url(f"{new}?utm_source=commons.wikimedia.org&utm_content=thumbnail",
                        "wikimedia_commons", "thumburl", image=True) == new
    session = Mock()
    session.get.side_effect = [response(301, headers={"Location": new}), response(200, b"image")]
    assert HttpClient(session).get(old, 1000) == b"image"
    session.get.side_effect = [response(301, headers={"Location": "https://thumb.wikimedia.org/private"})]
    with pytest.raises(FetchError, match="unsupported redirect"):
        HttpClient(session).get(old, 1000)


def test_commons_reports_sanitized_errors_and_backs_off_on_maxlag(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("tools.asset_http.time.sleep", sleep)
    session = Mock()
    url = "https://commons.wikimedia.org/w/api.php"
    session.get.side_effect = [
        response(200, b'{"error":{"code":"maxlag","info":"private host","lag":8}}', {"Retry-After": "7"}),
        response(200, b'{"query":{"pages":[]}}'),
    ]
    assert HttpClient(session).json(url) == {"query": {"pages": []}}
    assert any(call.args == (7.0,) for call in sleep.call_args_list)
    session.get.side_effect = [response(200, b'{"error":{"code":"badvalue","info":"private token"}}')]
    with pytest.raises(CommonsAPIError, match="badvalue") as error:
        HttpClient(session).json(url)
    assert "private" not in str(error.value)


def test_chicago_honors_iiif_config_and_stops_after_access_denial(tmp_path, monkeypatch):
    base = "https://www.artic.edu/iiif/2"
    assert chicago_iiif_base({"config": {"iiif_url": base}}) == base
    with pytest.raises(ProviderURLRejected):
        chicago_iiif_base({"config": {"iiif_url": "https://unrelated.example/iiif/2"}})
    http = Mock()
    http.json.return_value = {"config": {"iiif_url": base}, "data": [{
        "id": 22, "title": "Painting", "artwork_type_title": "Painting", "is_public_domain": True,
        "image_id": "2d484387-2509-5e8e-2c43-22f9981972eb",
    }]}
    http.get.side_effect = FetchError("www.artic.edu returned HTTP 403.", 403)
    manifest = Manifest(tmp_path, tmp_path / "assets/artwork_manifest.json", [])
    result = run_jobs(manifest, Sources(http), {("art_institute_of_chicago", "fine_art"): 25}, store_candidate)[0]
    assert result["download_attempts"] == 1 and result["transferred"] == 0
    assert "access denial" in result["provider_failure"]
    http.get.assert_called_once()


def test_backdrop_batch_requires_evidence_and_hash_before_promotion(tmp_path, monkeypatch):
    manifest = Manifest(tmp_path, tmp_path / "assets/artwork_manifest.json", [])
    entry = discovered_entry("tmdb", "cinematic", "17:/a.jpg", "Film promotional backdrop", "Film", 2005)
    manifest.add_discovered(entry)
    http = Mock()
    http.get.return_value = image_bytes((800, 600))
    store_candidate(manifest, entry, Sources(http), Candidate(
        "manual_review", "Review composition and rights.", "tmdb", "https://www.themoviedb.org/movie/17",
        "https://image.tmdb.org/t/p/w780/a.jpg", "tmdb_noncommercial_terms", "TMDB", external_id=17,
    ))
    report, sheet = tmp_path / "review.md", tmp_path / "approval.json"
    monkeypatch.setattr(config, "ARTWORK_REPORT_PATH", tmp_path / "report.md")
    export_review(manifest, report, sheet)
    assert "2005" in report.read_text(encoding="utf-8")
    assert apply_review(manifest, sheet) == 0
    document = read_json(sheet)
    row = document["approvals"][0]
    digest = row["sha256"]
    row.update(approved=True, permission_evidence="Verified item and permitted local display.", sha256="invalid")
    import json
    sheet.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AssetError, match="stale"):
        apply_review(manifest, sheet)
    assert manifest.records[entry.id]["status"] == "manual_review"
    row["sha256"] = digest
    sheet.write_text(json.dumps(document), encoding="utf-8")
    assert apply_review(manifest, sheet) == 1
    assert apply_review(manifest, sheet) == 0
    assert manifest.records[entry.id]["review_evidence"] == row["permission_evidence"]


def test_tmdb_verified_identity_and_multiple_review_backdrops():
    film = next(entry for entry in load_catalog(config.ARTWORK_CATALOG_PATH) if entry.title == "Interstellar")
    film = replace(film, category="cinematic", creator=film.title, manual_review=True, external_id=17)
    http = Mock()
    unit = {"width": 1920, "height": 1080, "iso_639_1": None}
    http.json.side_effect = [
        {"id": 17, "title": film.title, "release_date": "2014-11-01"},
        {"id": 17, "backdrops": [{**unit, "file_path": path} for path in ("/a.jpg", "/b.jpg", "/a.jpg", "/c.jpg")]},
        {"images": {"secure_base_url": "https://image.tmdb.org/t/p/", "backdrop_sizes": ["w780", "w1280"]}},
    ]
    candidates = Sources(http, "fixture").tmdb_images(film, limit=3)
    assert len({candidate.image_url for candidate in candidates}) == 3
    assert all(candidate.status == "manual_review" and candidate.external_id == 17 for candidate in candidates)
    http.json.side_effect = [{"id": 17, "title": film.title, "release_date": "2015-01-01"}]
    assert Sources(http, "fixture").tmdb_images(film)[0].image_url is None


def test_pipeline_continues_after_failure_deduplicates_and_resumes(tmp_path, monkeypatch):
    manifest_path = tmp_path / "assets/artwork_manifest.json"
    manifest = Manifest(tmp_path, manifest_path, [])
    jobs = {("cleveland", "fine_art"): 3, ("met", "fine_art"): 3}
    http = Mock()
    http.get.return_value = image_bytes(size=(750, 600))
    broken = Mock(side_effect=FetchError("Cleveland returned HTTP 403.", 403))
    matching = [met_record(met_payload(identifier), identifier) for identifier in (12, 13)]
    monkeypatch.setattr("tools.collection_sources.cleveland", broken)
    monkeypatch.setattr("tools.collection_sources.met", lambda *_: iter(matching))
    first = run_jobs(manifest, Sources(http), jobs, store_candidate)
    assert first[0]["provider_failure"] and first[1]["stored"] == 1 and first[1]["duplicate"] == 1
    assert first[1]["transferred"] == 2
    entry, _ = matching[0]
    path = manifest.existing(manifest.records[entry.id])
    assert path.is_file()
    reloaded = Manifest(tmp_path, manifest_path, [])
    assert reloaded.records[entry.id]["original_width"] == 750
    assert reloaded.records[entry.id]["image_url"].endswith("example.jpg")
    assert len(measure_coverage(tmp_path, manifest_path=tmp_path / "assets/artwork_manifest.json").assets) == 1
    http.get.reset_mock()
    second = run_jobs(reloaded, Sources(http), jobs, store_candidate)
    assert second[1]["skipped"] == 2
    http.get.assert_not_called()


def test_interrupted_manifest_commit_recovers_written_artwork(tmp_path, monkeypatch):
    path = tmp_path / "assets/artwork_manifest.json"
    manifest = Manifest(tmp_path, path, [])
    entry, candidate = met_record(met_payload(), 12)
    manifest.add_discovered(entry)
    http = Mock()
    http.get.return_value = image_bytes()
    save = manifest.save
    calls = iter((save, Mock(side_effect=OSError("Interrupted commit"))))
    monkeypatch.setattr(manifest, "save", lambda: next(calls)())
    with pytest.raises(OSError):
        store_candidate(manifest, entry, Sources(http), candidate)
    recovered = Manifest(tmp_path, path, [])
    assert recovered.records[entry.id]["status"] == "validated"
    assert len(measure_coverage(tmp_path, manifest_path=tmp_path / "assets/artwork_manifest.json").assets) == 1


@pytest.mark.parametrize("width,expected", [(49, 0), (50, 1), (69, 1), (70, 2), (84, 2), (85, 3),
                                            (115, 3), (116, 4), (140, 5), (160, 6), (190, 7),
                                            (240, 7), (241, 8)])
def test_exact_coverage_boundaries(width, expected):
    assert band(width, 100) == expected


@pytest.mark.parametrize("ratio", [0.25, 0.54, 0.81, 0.84, 1.16, 1.77, 4.0])
def test_unsupported_ratio_has_no_artwork_fallback(tmp_path, monkeypatch, ratio):
    monkeypatch.setattr(requests.Session, "get", Mock(side_effect=AssertionError("Network used")))
    poster = synthetic(tmp_path, "poster", category="movies", size=(80, 120))
    placeholder = synthetic(tmp_path, "placeholder", category="originals")
    manager = ArtworkManager(Inventory((poster,), (placeholder,), ()), seed=1)
    target = ArtworkTarget.from_size(round(ratio * 100), 100)
    assert manager.select_candidate(target) is None
    with pytest.raises(PreparationUnavailable):
        manager.prepare(target)
    assert manager.cache.stats.entries == 0


def test_metadata_cache_reuses_open_response_across_clients(tmp_path):
    session = Mock()
    url = "https://collectionapi.metmuseum.org/public/collection/v1/objects/12"
    first = HttpClient(session, metadata_cache=tmp_path)
    first.get = Mock(return_value=b'{"objectID": 12}')
    assert first.json(url)["objectID"] == 12
    second = HttpClient(session, metadata_cache=tmp_path)
    second.get = Mock(side_effect=AssertionError("Cached result should avoid requests"))
    assert second.json(url)["objectID"] == 12


@pytest.mark.parametrize("args", [
    ["--expand", "--dry-run"], ["--expand", "--provider", "met", "--collection", "fine_art", "--dry-run"],
    ["--inventory"], ["--coverage"], ["--failures"], ["--pending-authorization"],
])
def test_local_cli_commands_need_no_network(tmp_path, monkeypatch, args):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "ARTWORK_MANIFEST_PATH", tmp_path / "assets/artwork_manifest.json")
    monkeypatch.setattr(requests.Session, "get", Mock(side_effect=AssertionError("Network used")))
    assert main(args) == 0


@pytest.mark.parametrize("args", [[], ["--expand"], ["--expand", "--discover"]])
def test_live_provider_commands_are_deactivated_before_connecting(monkeypatch, args):
    request = Mock(side_effect=AssertionError("Archive must never connect"))
    monkeypatch.setattr(requests.Session, "get", request)
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    request.assert_not_called()
