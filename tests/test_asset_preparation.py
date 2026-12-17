"""Offline Phase 01 regressions with synthetic images and mocked HTTP."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest
import requests
from urllib3.exceptions import MaxRetryError, NameResolutionError

import config
from tools.asset_catalog import AssetError, load_catalog
from tools.asset_http import FetchError, HttpClient
from tools.asset_images import decode_image, orientation, prepare_image
from tools.artwork_manifest import Manifest, manifest_lock
from tools.artwork_sources import Candidate, MODEL_URL, Sources, authorized_sources
from tools.download_artwork import acquire, main as download_main
from tools.setup_assets import PLACEHOLDERS, prepare_model, prepare_placeholders, verify_model
from tools.validate_artwork import register, scan_artwork


@pytest.fixture
def catalog():
    return load_catalog(config.ARTWORK_CATALOG_PATH)


def image_bytes(size=(600, 900), color="#996644", format_name="PNG", **options):
    with Image.new("RGB", size, color) as image:
        result = BytesIO()
        image.save(result, format=format_name, **options)
        return result.getvalue()


def test_real_catalog_counts_and_unique_ids(catalog):
    assert len(catalog) == len({entry.id for entry in catalog}) == 235
    assert sum(entry.category == "movies" for entry in catalog) == 102
    assert sum(entry.artwork_type == "specific_scene" for entry in catalog) == 22


@pytest.mark.parametrize("mutation, message", [
    ("duplicate", "repeats artwork identifier"),
    ("unsafe", "unsafe identifier"),
    ("reserved", "unsafe identifier"),
    ("boolean_year", "invalid year"),
    ("invalid_source", "invalid category"),
    ("wrong_count", "totals do not match"),
])
def test_catalog_rejects_invalid_schema(tmp_path, mutation, message):
    data = json.loads(config.ARTWORK_CATALOG_PATH.read_text(encoding="utf-8"))
    if mutation == "duplicate":
        data["entries"][1]["id"] = data["entries"][0]["id"]
    elif mutation == "unsafe":
        data["entries"][0]["id"] = "../unsafe"
    elif mutation == "reserved":
        data["entries"][0]["id"] = "con"
    elif mutation == "boolean_year":
        data["entries"][0]["year"] = True
    elif mutation == "invalid_source":
        data["entries"][0]["preferred_source"] = "tmdb"
    else:
        data["category_counts"]["albums"] += 1
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(AssetError, match=message):
        load_catalog(path)


@pytest.mark.parametrize("format_name", ["PNG", "JPEG", "WEBP"])
def test_prepare_supported_image_formats_without_stretch(format_name):
    result = prepare_image(image_bytes((2000, 3000), format_name=format_name))
    assert (result.width, result.height) == (720, 1080)
    assert result.metadata()["orientation"] == "portrait"
    with decode_image(result.content) as decoded:
        assert decoded.size == (720, 1080)


def test_exif_orientation_and_no_upscaling():
    exif = Image.Exif()
    exif[274] = 6
    result = prepare_image(image_bytes((400, 250), format_name="JPEG", exif=exif))
    assert (result.width, result.height) == (250, 400)
    assert result.metadata()["quality_warning"]


def test_transparency_and_orientation_thresholds():
    output = BytesIO()
    with Image.new("RGBA", (85, 100), (0, 120, 255, 80)) as image:
        image.save(output, format="PNG")
    prepared = prepare_image(output.getvalue())
    with decode_image(prepared.content) as image:
        assert image.getpixel((1, 1)) == (0, 120, 255, 80)
    assert orientation(84, 100) == "portrait"
    assert orientation(85, 100) == orientation(115, 100) == "square"
    assert orientation(116, 100) == "landscape"


@pytest.mark.parametrize("data", [b"", b"<html>error</html>", b"\x89PNG\r\n\x1a\n"])
def test_corrupt_downloads_are_rejected(data):
    with pytest.raises(AssetError):
        prepare_image(data)


def test_pixel_budget_before_decoding(monkeypatch):
    monkeypatch.setattr(config, "ARTWORK_INPUT_MAX_PIXELS", 100)
    with pytest.raises(AssetError, match="pixel limit"):
        prepare_image(image_bytes((11, 10)))


def response(code, content=b"{}", headers=None):
    mock = Mock(spec=requests.Response)
    mock.status_code = code
    mock.headers = headers or {}
    mock.iter_content.return_value = iter([content])
    context = Mock()
    context.__enter__ = Mock(return_value=mock)
    context.__exit__ = Mock(return_value=False)
    return context


def test_http_rate_limit_then_success(monkeypatch):
    sleeper = Mock()
    monkeypatch.setattr("tools.asset_http.time.sleep", sleeper)
    session = Mock()
    session.get.side_effect = [response(429, headers={"Retry-After": "2"}), response(200, b'{"data":[]}')]
    result = HttpClient(session).json("https://api.artic.edu/api/v1/artworks/search")
    assert result == {"data": []}
    assert session.get.call_count == 2
    sleeper.assert_any_call(2.0)
    assert session.get.call_args.kwargs["timeout"] == config.REQUEST_TIMEOUT_SECONDS


def test_http_long_cooldown_and_dns_open_provider_circuit():
    session = Mock()
    session.get.return_value = response(429, headers={"Retry-After": "120"})
    http = HttpClient(session)
    for _ in range(2):
        with pytest.raises(FetchError, match="cooldown"):
            http.json("https://itunes.apple.com/search")
    assert session.get.call_count == 1
    cause = NameResolutionError("api.artic.edu", None, OSError("simulated lookup failure"))
    session.get.side_effect = requests.ConnectionError(MaxRetryError(None, "/api/v1/artworks", cause))
    for _ in range(2):
        with pytest.raises(FetchError, match="could not be resolved"):
            http.json("https://api.artic.edu/api/v1/artworks")
    assert session.get.call_count == 2


def test_http_credential_scope_and_redirect_block():
    session = Mock()
    http = HttpClient(session)
    with pytest.raises(FetchError, match="official API host"):
        http.get("https://image.tmdb.org/t/p/test", 100, token="test-marker")
    session.get.assert_not_called()
    session.get.return_value = response(302, headers={"Location": "https://unrelated.example/asset"})
    with pytest.raises(FetchError, match="unsupported redirect") as error:
        http.get("https://api.themoviedb.org/3/configuration", 100, token="test-marker")
    assert "test-marker" not in str(error.value)
    assert session.get.call_count == 1
    assert session.get.call_args.kwargs["headers"]["Authorization"] == "Bearer test-marker"


def test_http_limit_rejects_body_without_exposing_response():
    session = Mock()
    session.get.return_value = response(200, b"oversized")
    with pytest.raises(FetchError, match="size limit"):
        HttpClient(session).get("https://image.tmdb.org/t/p/test", 2)


def test_itunes_matches_album_metadata_but_blocks_local_artwork(catalog):
    album = catalog[0]
    http = Mock()
    http.json.return_value = {"results": [
        {"collectionName": "Blonde (Deluxe)", "collectionType": "Album", "artistName": "Frank Ocean", "collectionId": 1},
        {"collectionName": "Blonde", "collectionType": "Album", "artistName": "Frank Ocean", "collectionId": 2},
    ]}
    candidate = Sources(http).itunes(album)
    assert candidate.status == "restricted" and candidate.external_id == 2
    assert candidate.image_url is None
    assert http.json.call_args.kwargs["params"]["term"] == "Blonde Frank Ocean"


def tmdb_http(title="Interstellar", year="2014", kind="posters"):
    http = Mock()
    http.json.side_effect = [
        {"results": [
            {"id": 4, "title": title, "release_date": "1990-01-01"},
            {"id": 10, "title": title, "release_date": f"{year}-01-01"},
        ]},
        {kind: [
            {"file_path": "/odd.svg", "width": 500, "height": 900},
            {"file_path": "/exact.jpg", "width": 1600 if kind == "backdrops" else 1200,
             "height": 1900 if kind == "posters" else 900},
        ]},
        {"images": {"secure_base_url": "https://image.tmdb.org/t/p/", "poster_sizes": ["w500", "w780", "original"],
                    "backdrop_sizes": ["w300", "w780", "w1280", "original"]}},
    ]
    return http


def test_tmdb_exact_title_and_year_and_configured_image_sizes(catalog):
    entry = next(item for item in catalog if item.category == "movies")
    http = tmdb_http()
    result = Sources(http, "mock-token").resolve(entry)
    assert result.status == "validated"
    assert result.image_url == "https://image.tmdb.org/t/p/w780/exact.jpg"
    assert result.external_id == 10
    assert all(call.kwargs["token"] == "mock-token" for call in http.json.call_args_list)


def test_tmdb_specific_scene_never_resolves_a_generic_backdrop(catalog):
    scene = next(item for item in catalog if item.artwork_type == "specific_scene")
    http = tmdb_http(kind="backdrops")
    result = Sources(http, "mock-token").resolve(scene)
    assert result.status == "manual_review"
    assert result.image_url is None
    http.json.assert_not_called()


def test_tmdb_generic_backdrop_stages_candidate(catalog):
    entry = next(item for item in catalog if item.artwork_type == "film_backdrop")
    entry = replace(entry, year=2014, external_id=None)
    result = Sources(tmdb_http(entry.creator, kind="backdrops"), "mock-token").resolve(entry)
    assert result.status == "manual_review"
    assert "Promotional film backdrop" in result.reason
    assert result.image_url.endswith("/w1280/exact.jpg")


@pytest.mark.parametrize("entry_id, title, year, identifier, kind, status", [
    ("movies_kill_bill_volume_1", "Kill Bill: Vol. 1", 2003, 24, "posters", "validated"),
    ("movies_taxi_driver", "Taxi Driver", 1976, 103, "posters", "validated"),
    ("cinematic_dune_promotional_backdrop", "Dune", 2021, 438631, "backdrops", "manual_review"),
])
def test_pinned_film_id_disambiguates_and_accepts_volume_alias(catalog, entry_id, title, year, identifier, kind, status):
    entry = next(item for item in catalog if item.id == entry_id)
    assert (entry.year, entry.external_id) == (year, identifier)
    http = tmdb_http(title, str(year), kind)
    metadata, images, configuration = tuple(http.json.side_effect)
    http.json.side_effect = [dict(metadata["results"][1], id=identifier), images, configuration]
    result = Sources(http, "mock-token").resolve(entry)
    assert result.external_id == identifier
    assert result.status == status and result.image_url
    urls = [call.args[0] for call in http.json.call_args_list]
    assert urls[0].endswith(f"/movie/{identifier}")
    assert urls[1].endswith(f"/movie/{identifier}/images")
    assert all("/search/" not in url for url in urls)


@pytest.mark.parametrize("field, wrong", [("title", "Kill Bill: Vol. 2"), ("release_date", "2004-01-01"), ("id", 25)])
def test_pinned_identity_refuses_mismatching_details(catalog, field, wrong):
    entry = next(item for item in catalog if item.id == "movies_kill_bill_volume_1")
    model = {"title": "Kill Bill: Vol. 1", "release_date": "2003-10-10", "id": 24}
    model[field] = wrong
    http = Mock()
    http.json.return_value = model
    result = Sources(http, "mock-token").resolve(entry)
    assert result.status == "manual_review" and not result.image_url
    assert http.json.call_count == 1


@pytest.mark.parametrize("preferred", ["art_institute_of_chicago", "wikimedia_commons"])
def test_fine_art_fallback_after_either_provider_fails(catalog, preferred):
    entry = replace(next(item for item in catalog if item.category == "fine_art"), preferred_source=preferred)
    sources = Sources(Mock())
    alternate = {"wikimedia_commons", "art_institute_of_chicago"}.difference({preferred}).pop()
    adapters = {"wikimedia_commons": "commons", "art_institute_of_chicago": "chicago"}
    setattr(sources, adapters[preferred], Mock(side_effect=FetchError("Provider returned HTTP 403.", 403)))
    setattr(sources, adapters[alternate], Mock(return_value=Candidate(
        "manual_review", "Matched title, creator and rights.", alternate, image_url="https://example.test/work",
    )))
    result = sources.resolve(entry)
    assert result.source == alternate and result.image_url
    assert [(item["provider"], item["status"]) for item in result.provider_diagnostics] == [
        (preferred, "failed"), (alternate, "matched"),
    ]


def test_fine_art_retains_commons_result_after_chicago_access_denial(catalog):
    entry = next(item for item in catalog if item.category == "fine_art")
    sources = Sources(Mock())
    sources.commons = Mock(return_value=Candidate("manual_review", "Commons metadata needs review.", "wikimedia_commons"))
    sources.chicago = Mock(side_effect=FetchError("api.artic.edu returned HTTP 403.", 403))
    result = sources.resolve(entry)
    assert (result.source, result.status) == ("wikimedia_commons", "manual_review")
    assert [item["reason"] for item in result.provider_diagnostics] == [
        "Commons metadata needs review.", "api.artic.edu returned HTTP 403.",
    ]


def test_fine_art_image_failure_falls_back_and_persists_diagnostics(catalog, tmp_path):
    entry = next(item for item in catalog if item.category == "fine_art")
    path = tmp_path / "assets/artwork_manifest.json"
    manifest = Manifest(tmp_path, path, [entry])
    http = Mock()
    http.get.side_effect = [FetchError("Commons image returned HTTP 403.", 403), image_bytes()]
    sources = Sources(http)
    sources.commons = Mock(return_value=Candidate(
        "manual_review", "Commons matched.", "wikimedia_commons", image_url="https://upload.wikimedia.org/c.png",
    ))
    sources.chicago = Mock(return_value=Candidate(
        "manual_review", "Museum matched.", "art_institute_of_chicago", image_url="https://www.artic.edu/c.png",
    ))
    acquire(manifest, [entry], sources, {})
    saved = Manifest(tmp_path, path, [entry])
    record = saved.records[entry.id]
    assert record["status"] == "manual_review" and record["source"] == "art_institute_of_chicago"
    assert saved.existing(record).is_file()
    assert [(item["stage"], item["status"]) for item in record["provider_diagnostics"]] == [
        ("metadata", "matched"), ("image", "failed"), ("metadata", "matched"),
    ]
    assert "Commons image returned HTTP 403." in saved.render_report()


def test_api_headers_scoped_to_documented_providers(monkeypatch):
    monkeypatch.setenv("CADRE_ARTWORK_CONTACT_EMAIL", "operator@example.test")
    session = Mock()
    session.get.side_effect = [response(200), response(200), response(200)]
    http = HttpClient(session)
    http.json("https://api.artic.edu/api/v1/artworks/search")
    http.json("https://commons.wikimedia.org/w/api.php")
    http.json("https://api.themoviedb.org/3/movie/24", token="mock-token")
    museum, wiki, tmdb = [call.kwargs["headers"] for call in session.get.call_args_list]
    assert museum["AIC-User-Agent"] == "CADRE-35/1.0 (operator@example.test)"
    assert "operator@example.test" in wiki["User-Agent"]
    assert "AIC-User-Agent" not in wiki and "operator@example.test" not in str(tmdb)
    assert all(headers["Accept"] == "application/json" for headers in (museum, wiki, tmdb))


@pytest.mark.parametrize("failure", [requests.ConnectionError, requests.ReadTimeout])
def test_jikan_unreachable_is_deferred_after_one_retry(failure, monkeypatch):
    monkeypatch.setattr("tools.asset_http.time.sleep", lambda _seconds: None)
    session = Mock()
    session.get.side_effect = failure("simulated error")
    http = HttpClient(session)
    with pytest.raises(FetchError):
        http.json("https://api.jikan.moe/v4/anime")
    assert session.get.call_count == 2
    with pytest.raises(FetchError, match="Skipped for this run"):
        http.json("https://api.jikan.moe/v4/anime")
    assert session.get.call_count == 2


def test_http_403_disables_museum_for_current_run_without_retry():
    session = Mock()
    session.get.return_value = response(403)
    http = HttpClient(session)
    with pytest.raises(FetchError, match="HTTP 403"):
        http.json("https://api.artic.edu/api/v1/artworks/search")
    with pytest.raises(FetchError, match="Skipped for this run"):
        http.json("https://api.artic.edu/api/v1/artworks/search")
    assert session.get.call_count == 1


def test_targeted_dry_run_for_catalog_ids(capsys):
    assert download_main(["--dry-run", "--id", "movies_kill_bill_volume_1", "--id", "movies_taxi_driver"]) == 0
    output = capsys.readouterr().out
    assert "movies_kill_bill_volume_1" in output and "movies_taxi_driver" in output
    assert "Dry run evaluated 2 entries" in output
    assert "cinematic_dune_promotional_backdrop" not in output


def test_aic_exact_artist_title_and_public_domain_stage(catalog):
    entry = next(item for item in catalog if item.category == "fine_art")
    hit = {
        "id": 77, "title": entry.title, "artist_title": entry.creator,
        "date_start": 1878, "date_end": 1889, "is_public_domain": True,
        "image_id": "26fae9b7-4c05-1bdd-430e-3ff22f6b3d0b",
    }
    http = Mock()
    http.json.return_value = {"data": [dict(hit, artist_title="Different artist"), hit]}
    result = Sources(http).chicago(entry)
    assert result.status == "manual_review"
    assert result.rights_status == "cc0"
    assert result.image_url.endswith("/full/843,/0/default.jpg")
    http.json.return_value = {"data": [dict(hit, is_public_domain=False)]}
    assert Sources(http).chicago(entry).image_url is None


def test_commons_matches_structured_metadata_and_license(catalog):
    entry = next(item for item in catalog if item.category == "fine_art")
    fields = {"ObjectName": entry.title, "Artist": f"<b>{entry.creator}</b>", "DateTimeOriginal": "1889",
              "LicenseShortName": "Public domain"}
    image = {
        "extmetadata": {key: {"value": value} for key, value in fields.items()},
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.png",
        "thumburl": "https://upload.wikimedia.org/wikipedia/commons/a/aa/Example.png",
    }
    http = Mock()
    http.json.return_value = {"query": {"pages": [{"pageid": 1, "imageinfo": [image]}]}}
    result = Sources(http).resolve(entry)
    assert result.status == "manual_review" and result.rights_status == "public_domain"
    assert result.image_url == image["thumburl"]


def test_jikan_identity_is_never_artwork_permission(catalog):
    entry = next(item for item in catalog if item.category == "anime")
    http = Mock()
    http.json.return_value = {"data": [{"title": "Akira: Other Edition", "mal_id": 2},
                                     {"title_english": "Akira", "mal_id": 1}]}
    result = Sources(http).resolve(entry)
    assert result.external_id == 1 and result.status == "manual_review"
    assert result.image_url is None


def test_authorized_publisher_adapter_checks_exact_catalog_binding(catalog, tmp_path):
    entry = next(item for item in catalog if item.category == "gaming")
    file = tmp_path / "permission.json"
    source = {
        "title": entry.title, "creator": entry.creator, "year": entry.year,
        "artwork_type": entry.artwork_type, "verified_match": True, "attribution": "Example publisher",
        "source_url": "https://publisher.example/media", "image_url": "https://publisher.example/asset.png",
        "permission_url": "https://publisher.example/permissions",
    }
    file.write_text(json.dumps({entry.id: source}), encoding="utf-8")
    assert authorized_sources(file, catalog)[entry.id].status == "validated"
    source["title"] = "Different title"
    file.write_text(json.dumps({entry.id: source}), encoding="utf-8")
    with pytest.raises(AssetError, match="exact catalog metadata"):
        authorized_sources(file, catalog)


def test_acquisition_resume_duplicate_retry_and_report(catalog, tmp_path):
    entries = [entry for entry in catalog if entry.category == "movies"][:3]
    path = tmp_path / "assets/artwork_manifest.json"
    manifest = Manifest(tmp_path, path, entries)
    sources = Mock()
    sources.resolve.return_value = Candidate("validated", "Fixture", "tmdb", image_url="https://example.test/image")
    artwork = image_bytes()
    sources.http.get.side_effect = [artwork, artwork, FetchError("Expected network failure.")]
    acquire(manifest, entries, sources, {})
    assert [manifest.records[item.id]["status"] for item in entries] == ["validated", "failed", "failed"]
    assert manifest.records[entries[1].id]["duplicate_of"] == entries[0].id
    reloaded = Manifest(tmp_path, path, entries)
    assert reloaded.last_run["downloaded"] == 1
    assert "Verified provider downloads on disk 1" in reloaded.render_report()
    sources.http.get.reset_mock(side_effect=True)
    sources.http.get.side_effect = [image_bytes(color="blue"), image_bytes(color="green")]
    acquire(reloaded, entries, sources, {}, retry_failed=True)
    assert sources.http.get.call_count == 2
    assert all(item["status"] == "validated" for item in reloaded.records.values())
    sources.reset_mock()
    acquire(Manifest(tmp_path, path, entries), entries, sources, {})
    sources.resolve.assert_not_called()


def test_staged_candidate_registration_promotes_without_reencoding(catalog, tmp_path, monkeypatch):
    entry = next(item for item in catalog if item.artwork_type == "film_backdrop")
    path = tmp_path / "assets/artwork_manifest.json"
    monkeypatch.setattr(config, "ARTWORK_REPORT_PATH", tmp_path / "report.md")
    manifest = Manifest(tmp_path, path, [entry])
    prepared = prepare_image(image_bytes((900, 600)))
    manifest.store_image(entry, prepared, {"status": "manual_review", "source": "tmdb"}, downloaded=True)
    stage = manifest.existing(manifest.records[entry.id])
    assert "artwork_review" in stage.parts and stage.exists()
    register(Manifest(tmp_path, path, [entry]), entry.id, None, None, None)
    saved = Manifest(tmp_path, path, [entry])
    record = saved.records[entry.id]
    assert record["status"] == "validated" and record["verified_match"]
    assert saved.existing(record).read_bytes() == prepared.content
    assert not stage.exists()


def test_recover_after_image_write_and_missing_file(catalog, tmp_path):
    entry = next(item for item in catalog if item.category == "movies")
    path = tmp_path / "assets/artwork_manifest.json"
    manifest = Manifest(tmp_path, path, [entry])
    prepared = prepare_image(image_bytes())
    manifest.store_image(entry, prepared, {"status": "validated"}, downloaded=True)
    record = manifest.records[entry.id]
    target = manifest.existing(record)
    record.update(status="downloaded", target_status="validated")
    manifest.save()
    assert Manifest(tmp_path, path, [entry]).records[entry.id]["status"] == "validated"
    target.unlink()
    assert Manifest(tmp_path, path, [entry]).records[entry.id]["status"] == "failed"


def test_manifest_rejects_concurrent_writer(tmp_path):
    path = tmp_path / "manifest.json"
    with manifest_lock(path), pytest.raises(AssetError, match="Another artwork command"):
        with manifest_lock(path):
            pytest.fail("Concurrent manifest writer obtained the lock.")
    with manifest_lock(path):
        assert True


def test_scan_detects_loose_corrupt_and_duplicate_files(tmp_path):
    category = tmp_path / "movies"
    category.mkdir()
    original = image_bytes()
    (category / "a.png").write_bytes(original)
    (category / "b.png").write_bytes(original)
    (category / "c.jpg").write_bytes(b"bad")
    assert scan_artwork(tmp_path) == (1, 2)


def test_model_setup_verifies_before_atomic_publish_and_reuses(tmp_path, monkeypatch):
    model = tmp_path / "model.task"
    http = Mock()
    http.get.return_value = b"fixture-task-data"
    verifier = Mock(side_effect=AssetError("Invalid model fixture."))
    monkeypatch.setattr("tools.setup_assets.verify_model", verifier)
    with pytest.raises(AssetError):
        prepare_model(model, http)
    assert not model.exists()
    verifier.side_effect = None
    assert "Official Hand Landmarker downloaded" in prepare_model(model, http)
    assert model.read_bytes() == b"fixture-task-data"
    http.get.assert_called_with(MODEL_URL, config.MODEL_MAX_BYTES)
    http.reset_mock()
    assert "Existing Hand Landmarker verified" in prepare_model(model, http)
    http.get.assert_not_called()


def test_placeholders_are_original_size_and_reproducible(tmp_path):
    prepare_placeholders(tmp_path)
    for name, (size, _) in PLACEHOLDERS.items():
        with Image.open(tmp_path / f"cadre_{name}.png") as image:
            assert image.size == size
            assert orientation(*image.size) == name
    prepare_placeholders(tmp_path, check=True)


def test_model_structure_rejects_html_before_native_loading():
    with pytest.raises(AssetError, match="intact Hand Landmarker"):
        verify_model(b"<html>server error</html>")


def test_dry_run_and_offline_status_require_no_network_or_credentials(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "assets/artwork_manifest.json"
    report = tmp_path / "report.md"
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "ARTWORK_MANIFEST_PATH", manifest)
    monkeypatch.setattr(config, "ARTWORK_REPORT_PATH", report)
    request = Mock(side_effect=AssertionError("Dry-run and offline modes must not make requests"))
    monkeypatch.setattr(requests.Session, "get", request)
    assert download_main(["--all", "--dry-run"]) == 0
    assert "Dry run evaluated 235 entries" in capsys.readouterr().out
    assert not manifest.exists() and not report.exists()
    assert download_main(["--all", "--offline"]) == 0
    assert "Entries processed in the last run 235" in report.read_text(encoding="utf-8")
    assert download_main(["--report"]) == 0
    assert "Eligible images 0" in capsys.readouterr().out
    request.assert_not_called()
