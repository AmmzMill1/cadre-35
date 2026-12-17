"""Offline regression tests for the review and import of local album covers."""

import json
from pathlib import Path

from PIL import Image
import pytest

import config
from tools.artwork_manifest import Manifest
from tools.asset_catalog import Entry, load_catalog
from tools.asset_images import sha256
from tools.manual_albums import filename_index, import_review, scan_albums, write_review
from tools.validate_artwork import main as validate_main


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "manual_artwork" / "albums"
    source.mkdir(parents=True)
    review = source.parent / "album-review.json"
    manifest_path = tmp_path / "assets" / "artwork_manifest.json"
    catalog = load_catalog(config.ARTWORK_CATALOG_PATH)
    return source, review, Manifest(tmp_path, manifest_path, catalog), catalog


def make_image(path: Path, size=(640, 640), color=(25, 100, 180)):
    with Image.new("RGB", size, color) as image:
        image.save(path)
    return path


def confirm_rows(path, updates):
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["entries"]:
        if row["file"] in updates:
            row.update({
                "authorized": True, "attribution": "Test Art Credit",
                "source_reference": "Authorized synthetic test fixture", **updates[row["file"]],
            })
    path.write_text(json.dumps(data), encoding="utf-8")


def test_review_discovers_supported_formats_and_flags_invalid_and_duplicates(setup):
    folder, review, manifest, _ = setup
    original = make_image(folder / "FRANK OCEAN - Blonde.JPG")
    make_image(folder / "Tyler, the Creator - IGOR.jpeg", color=(40, 20, 100))
    make_image(folder / "pink_floyd_dark_side_of_the_moon.png", (1200, 1200), (2, 80, 140))
    make_image(folder / "Channel Orange (Frank Ocean).webp", (400, 450), (20, 40, 60))
    (folder / "Z copy.jpg").write_bytes(original.read_bytes())
    (folder / "corrupt.png").write_bytes(b"not an image")
    (folder / "notes.txt").write_text("ignore", encoding="utf-8")
    write_review(manifest, review)
    records = {row["file"]: row for row in json.loads(review.read_text(encoding="utf-8"))["entries"]}
    assert len(records) == 6
    assert records[original.name]["catalog_id"] == "albums_frank_ocean_blonde"
    assert records["Tyler, the Creator - IGOR.jpeg"]["catalog_id"] == "albums_tyler_the_creator_igor"
    assert records["Channel Orange (Frank Ocean).webp"]["catalog_id"] == "albums_frank_ocean_channel_orange"
    dark_side = records["pink_floyd_dark_side_of_the_moon.png"]
    assert dark_side["catalog_id"] == "albums_pink_floyd_the_dark_side_of_the_moon"
    assert dark_side["output_dimensions"] == [1080, 1080]
    assert records["Z copy.jpg"]["state"] == "duplicate"
    assert records["corrupt.png"]["state"] == "invalid"
    assert not any(row["authorized"] for row in records.values())
    assert import_review(manifest, review)["imported"] == 0
    assert not manifest.path.exists()


def test_title_only_match_flags_ambiguous_artist(setup):
    folder, _, manifest, _ = setup
    artist = Entry("albums_other_blonde", "Blonde", "albums", "album_cover", "itunes", "Blonde", "square", False, "Another Artist")
    assert filename_index([*manifest.catalog.values(), artist])["blonde"] == {
        "albums_frank_ocean_blonde", "albums_other_blonde",
    }
    manifest.catalog[artist.id] = artist
    make_image(folder / "Blonde.png")
    row = scan_albums(manifest)[0]
    assert row["match"] == "ambiguous"
    assert row["catalog_id"] is None


def test_authorized_batch_preserves_sources_and_supports_additional_album(setup):
    folder, review, manifest, catalog = setup
    original = make_image(folder / "Frank Ocean - Blonde.png", (1200, 900))
    extra = make_image(folder / "Tame Impala Loser.png", color=(85, 15, 20))
    before = {file: sha256(file.read_bytes()) for file in (original, extra)}
    write_review(manifest, review)
    assert next(row for row in scan_albums(manifest) if row["file"] == extra.name)["match"] == "unmatched"
    confirm_rows(review, {
        original.name: {"source_url": "https://example.test/album", "permission_url": "https://example.test/rights"},
        extra.name: {"additional_album": {"title": "Loser", "artist": "Tame Impala"}},
    })
    assert import_review(manifest, review)["imported"] == 2
    reloaded = Manifest(manifest.root, manifest.path, catalog)
    assert len(reloaded.supplemental) == 1
    assert f"Catalog entries {len(catalog)}. Supplemental albums 1." in reloaded.render_report()
    record = reloaded.records["albums_frank_ocean_blonde"]
    assert record["rights_status"] == "user_attested_permission"
    assert record["source_url"] == "https://example.test/album"
    assert record["license_url"] == "https://example.test/rights"
    assert record["manual_import"]["input_dimensions"] == [1200, 900]
    with Image.open(reloaded.existing(record)) as image:
        assert image.size == (1080, 810)
        assert image.getpixel((12, 12)) == (25, 100, 180)
    assert {file: sha256(file.read_bytes()) for file in before} == before
    before_manifest = reloaded.path.read_bytes()
    assert import_review(reloaded, review)["existing"] == 2
    assert reloaded.path.read_bytes() == before_manifest


def test_changed_source_clears_confirmation_and_cannot_use_stale_review(setup):
    folder, review, manifest, _ = setup
    original = make_image(folder / "frank_ocean_blonde.png")
    write_review(manifest, review)
    confirm_rows(review, {original.name: {
        "release_metadata": {"title": "Blonde", "artist": "Frank Ocean"},
        "origin_asset_url": "https://example.test/original.png",
        "attribution_note": "Example review note",
    }})
    write_review(manifest, review)
    refreshed = json.loads(review.read_text(encoding="utf-8"))["entries"][0]
    assert refreshed["authorized"]
    assert refreshed["release_metadata"] == {"title": "Blonde", "artist": "Frank Ocean"}
    assert refreshed["origin_asset_url"] == "https://example.test/original.png"
    assert refreshed["attribution_note"] == "Example review note"
    make_image(original, color=(99, 22, 58))
    assert import_review(manifest, review)["failed"] == 1
    write_review(manifest, review)
    assert not json.loads(review.read_text(encoding="utf-8"))["entries"][0]["authorized"]
    assert not manifest.path.exists()


def test_same_image_cannot_import_for_two_titles_or_replace_existing_cover(setup):
    folder, review, manifest, _ = setup
    original = make_image(folder / "blonde.png")
    second = folder / "channel_orange.png"
    second.write_bytes(original.read_bytes())
    write_review(manifest, review)
    confirm_rows(review, {original.name: {}, second.name: {}})
    counts = import_review(manifest, review)
    assert counts["imported"] == 1 and counts["duplicates"] == 1
    record = manifest.records["albums_frank_ocean_blonde"]
    checksum = sha256(manifest.existing(record).read_bytes())
    make_image(original, color=(10, 20, 30))
    write_review(manifest, review)
    confirm_rows(review, {original.name: {}})
    assert import_review(manifest, review)["failed"] == 1
    assert sha256(manifest.existing(record).read_bytes()) == checksum


def test_cli_writes_updated_acquisition_report_only_after_approved_import(setup, monkeypatch):
    folder, review, manifest, _ = setup
    report = manifest.root / "ARTWORK_ACQUISITION_REPORT.md"
    monkeypatch.setattr(config, "PROJECT_ROOT", manifest.root)
    monkeypatch.setattr(config, "ARTWORK_MANIFEST_PATH", manifest.path)
    monkeypatch.setattr(config, "ARTWORK_REPORT_PATH", report)
    original = make_image(folder / "frank_ocean_blonde.webp")
    assert validate_main(["--review-albums", str(review)]) == 0
    assert validate_main(["--import-albums", str(review)]) == 0
    assert not report.exists()
    confirm_rows(review, {original.name: {}})
    assert validate_main(["--import-albums", str(review)]) == 0
    assert "Eligible images 1" in report.read_text(encoding="utf-8")
    assert "Test Art Credit" in report.read_text(encoding="utf-8")

    checkpoint = json.loads(manifest.path.read_text(encoding="utf-8"))
    record = next(row for row in checkpoint["entries"] if row["id"] == "albums_frank_ocean_blonde")
    record.update(status="downloaded", target_status="validated")
    manifest.path.write_text(json.dumps(checkpoint), encoding="utf-8")
    report.unlink()
    assert validate_main(["--import-albums", str(review)]) == 0
    assert "Eligible images 1" in report.read_text(encoding="utf-8")
    saved = json.loads(manifest.path.read_text(encoding="utf-8"))
    assert next(row for row in saved["entries"] if row["id"] == record["id"])["status"] == "validated"


def test_cov_queue_and_batch_preserve_provenance_and_enforce_dimensions(setup):
    from urllib.parse import parse_qs, urlsplit

    from src.artwork_inventory import load_archived_inventory, load_inventory
    from src.artwork_manager import ArtworkManager, ArtworkTarget
    from tools.cov_album_search import report, search_url

    folder, review, manifest, _ = setup
    good = make_image(folder / "albums_frank_ocean_blonde.png", (1200, 1200))
    small = make_image(folder / "albums_frank_ocean_channel_orange.png", (590, 700), (0, 40, 180))
    write_review(manifest, review, min_side=600)
    data = json.loads(review.read_text(encoding="utf-8"))
    assert any(row.get("resolution_warning") for row in data["entries"] if row["file"] == small.name)
    discovery = search_url("Frank Ocean", "Blonde")
    encoded = parse_qs(urlsplit(search_url("Tyler, the Creator", "X&Y + Café")).query)
    assert encoded == {"artist": ["Tyler, the Creator"], "album": ["X&Y + Café"]}
    confirm_rows(review, {
        good.name: {"discovery_url": discovery, "source_url": "https://label.example/releases/blonde"},
        small.name: {},
    })
    counts = import_review(manifest, review, min_side=600)
    assert counts["failed"] == 2 and counts["imported"] == 0
    confirm_rows(review, {good.name: {"permission_reference": "Synthetic permission fixture"}})
    write_review(manifest, review, min_side=600)
    counts = import_review(manifest, review, min_side=600)
    assert counts["imported"] == 1 and counts["failed"] == 1
    record = manifest.records["albums_frank_ocean_blonde"]
    assert (record["width"], record["height"]) == (1080, 1080)
    assert record["manual_import"]["discovery_url"] == discovery
    assert record["manual_import"]["permission_reference"] == "Synthetic permission fixture"
    inventory = load_archived_inventory(manifest.root, manifest_path=manifest.path, catalog_path=config.ARTWORK_CATALOG_PATH)
    from src.artwork_images import decode_artwork
    assert not load_inventory(manifest.root).eligible
    result = decode_artwork(inventory.eligible[0])
    assert inventory.eligible[0].category == "albums"
    document = report(manifest.root, config.ARTWORK_CATALOG_PATH, manifest.path)
    assert "Missing manifest catalog albums (49)" in document
    assert discovery not in document
