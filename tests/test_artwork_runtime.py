"""Offline artwork eligibility, selection, image preparation and cache tests."""

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest

import config
from src.artwork_images import DecodedCache, decode_artwork, fit_artwork
from src.artwork_inventory import Artwork, Inventory, load_archived_inventory, load_inventory
from src.artwork_manager import ArtworkManager, ArtworkTarget, PreparationUnavailable, classify_ratio
from src.geometry import Rectangle
from src.stability import Composition
from src.state_machine import CaptureEvent
from tools.asset_catalog import AssetError


def synthetic(root, name, *, category="albums", size=(180, 180), rgb=(189, 41, 6), mode="RGB",
              ext="png", exif=None, dimensions=None, crop=False):
    path = root / "assets" / "artwork" / category / f"{name}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new(mode, size, rgb) as image:
        image.save(path, **({"exif": exif} if exif else {}))
    return Artwork(name, name, category, "album_cover", path, *(dimensions or size),
                   sha256(path.read_bytes()).hexdigest(), source="personal_local", crop_allowed=crop)


def record(root, artwork, **changes):
    return {
        "id": artwork.identifier, "title": artwork.title, "category": artwork.category,
        "status": "validated", "verified_match": True, "local_path": artwork.path.relative_to(root).as_posix(),
        "width": artwork.width, "height": artwork.height, "sha256": artwork.sha256,
        "source": "user_supplied", "rights_status": "user_attested_permission", "attribution": "Synthetic fixture",
        **changes,
    }


def manifest(root, rows):
    path = root / "assets" / "artwork_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "1.0", "entries": rows}), encoding="utf-8")
    return path


def test_inventory_only_accepts_validated_approved_records_and_uses_dimensions(tmp_path):
    ok = synthetic(tmp_path, "approved", size=(160, 200))
    duplicate = synthetic(tmp_path, "duplicate", size=(160, 200))
    other = synthetic(tmp_path, "other")
    manifest(tmp_path, [
        record(tmp_path, ok, orientation="square", original_width=960, original_height=1200),
        record(tmp_path, duplicate),
        record(tmp_path, other, status="manual_review"),
        record(tmp_path, replace(other, identifier="restricted"), status="restricted"),
        record(tmp_path, replace(other, identifier="unverified"), rights_status="unverified"),
        record(tmp_path, replace(other, identifier="unknown"), local_path="assets/artwork/albums/unknown.png"),
        record(tmp_path, replace(other, identifier="escaped"), local_path="../escaped.png"),
        {"not": "a record"},
    ])
    inventory = load_archived_inventory(tmp_path)
    assert not load_inventory(tmp_path).eligible
    assert [asset.identifier for asset in inventory.eligible] == ["approved"]
    assert inventory.eligible[0].orientation == "portrait"
    assert inventory.eligible[0].original_dimensions == (960, 1200)
    assert len(inventory.warnings) == 8  # Five manifest issues and three missing originals.


def test_manifest_missing_or_invalid_and_unregistered_artwork_stays_excluded(tmp_path):
    synthetic(tmp_path, "unlisted")
    assert not load_inventory(tmp_path).eligible
    path = manifest(tmp_path, [])
    path.write_text("broken", encoding="utf-8")
    assert not load_inventory(tmp_path).eligible
    assert "valid JSON" in load_inventory(tmp_path).warnings[0]


def test_project_originals_are_verified_and_provide_all_three_orientations(tmp_path):
    source = config.PLACEHOLDER_DIRECTORY
    destination = tmp_path / "assets" / "placeholders"
    destination.mkdir(parents=True)
    for path in source.glob("cadre_*.png"):
        (destination / path.name).write_bytes(path.read_bytes())
    archive = load_archived_inventory(tmp_path)
    assert len(archive.originals) == 3
    assert not load_inventory(tmp_path).originals
    manager = ArtworkManager(archive)
    with pytest.raises(PreparationUnavailable):
        manager.prepare(ArtworkTarget.from_size(100, 100))


@pytest.mark.parametrize("ratio,label", [
    (.549, "unsupported"), (.55, "portrait"), (2/3, "portrait"), (.8, "portrait"),
    (.801, "unsupported"), (.849, "unsupported"), (.85, "square"), (1, "square"),
    (1.15, "square"), (1.151, "unsupported"), (1.77, "unsupported"),
])
def test_orientation_boundaries(ratio, label):
    assert classify_ratio(ratio) == label


@pytest.mark.parametrize("size", [(0, 2), (-1, 2), (True, 8), (1.5, 2), (9999999, 9999999)])
def test_invalid_target_dimensions(size):
    with pytest.raises(AssetError):
        ArtworkTarget.from_size(*size)


def test_ranking_excludes_managed_and_obsolete_art_and_selects_family(tmp_path):
    album = synthetic(tmp_path, "album", size=(100, 100))
    game = synthetic(tmp_path, "game", category="gaming", size=(105, 100))
    movie = synthetic(tmp_path, "movie", category="movies", size=(90, 150))
    tv = synthetic(tmp_path, "tv", category="television", size=(100, 150))
    managed = replace(tv, identifier="managed", source="tmdb")
    manager = ArtworkManager(Inventory((game, movie, album, tv, managed), (), ()), seed=2)
    assert manager.prepare(ArtworkTarget.from_size(100, 100)).artwork is album
    target = ArtworkTarget.from_size(100, 150)
    assert [row.artwork for row in manager.rank(target)] == [tv, movie]
    first = manager.prepare(target)
    manager.commit_presented(first)
    assert {first.artwork, manager.prepare(target).artwork} == {movie, tv}


def test_history_is_seeded_transactional_bounded_and_avoids_repetition(tmp_path):
    candidates = tuple(synthetic(tmp_path, f"album_{i}", rgb=(i, 10, 220)) for i in range(12))
    inventory = Inventory(candidates, (), ())
    managers = [ArtworkManager(inventory, seed=35), ArtworkManager(inventory, seed=35)]
    target = ArtworkTarget.from_size(100, 100)
    sequences = []
    for manager in managers:
        assert manager.prepare(target).artwork in candidates and not manager.recent
        ids = []
        for _ in range(24):
            result = manager.prepare(target)
            manager.commit_presented(result)
            ids.append(result.artwork.identifier)
        assert len(manager.recent) == 10
        assert len(set(ids[:11])) == 11 and all(a != b for a, b in zip(ids, ids[1:]))
        with pytest.raises(AssetError, match="already committed"):
            manager.commit_presented(result)
        sequences.append(ids)
    assert sequences[0] == sequences[1]


def test_ranking_prefers_original_proportions_when_present(tmp_path):
    target = ArtworkTarget.from_size(100, 100)
    recorded_square = replace(synthetic(tmp_path, "original_square", size=(105, 100)), original_dimensions=(200, 200))
    prepared_square = replace(synthetic(tmp_path, "prepared_square"), original_dimensions=(210, 200))
    manager = ArtworkManager(Inventory((prepared_square, recorded_square), (), ()))
    assert [item.artwork for item in manager.rank(target)] == [recorded_square, prepared_square]


def test_small_pool_relaxes_history_but_never_forces_incompatible_art(tmp_path):
    first = synthetic(tmp_path, "first")
    second = synthetic(tmp_path, "second", size=(125, 100))
    incompatible = synthetic(tmp_path, "third", category="movies", size=(50, 120))
    manager = ArtworkManager(Inventory((first, second, incompatible), (), ()), seed=1)
    target = ArtworkTarget.from_size(100, 100)
    selections = []
    for _ in range(6):
        result = manager.prepare(target)
        manager.commit_presented(result)
        selections.append(result.artwork.identifier)
    assert selections == ["first", "second"] * 3
    single = ArtworkManager(Inventory((first,), (), ()))
    single.commit_presented(single.prepare(target))
    assert single.prepare(target).artwork is first


def test_failed_file_falls_through_and_ticket_does_not_commit(tmp_path):
    first = synthetic(tmp_path, "first")
    second = synthetic(tmp_path, "second", size=(125, 100))
    manager = ArtworkManager(Inventory((first, second), (), ()))
    first.path.write_bytes(b"this is not the validated image")
    result = manager.prepare(ArtworkTarget.from_size(100, 100))
    assert result.artwork is second and result.failures and not manager.recent
    with pytest.raises(AssetError):
        ArtworkManager(manager.inventory).commit_presented(result)
    manager.commit_presented(result)
    second.path.unlink()
    # The trusted decoded buffer is still cached until eviction. A new manager verifies the bytes again.
    with pytest.raises(PreparationUnavailable):
        ArtworkManager(manager.inventory).prepare(ArtworkTarget.from_size(100, 100))


def test_corrupt_and_unsupported_format_are_rejected_even_with_matching_digest(tmp_path):
    asset = synthetic(tmp_path, "fixture")
    for content in (b"<html>not artwork", b"garbage"):
        asset.path.write_bytes(content)
        with pytest.raises(AssetError):
            decode_artwork(replace(asset, sha256=sha256(content).hexdigest()))
    with Image.new("RGB", (2, 2)) as image:
        image.save(asset.path, format="BMP")
    with pytest.raises(AssetError, match="format"):
        decode_artwork(replace(asset, sha256=sha256(asset.path.read_bytes()).hexdigest()))


def test_decode_exif_rgb_grayscale_alpha_and_formats(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    rotated = synthetic(tmp_path, "rotate", size=(60, 30), ext="jpg", exif=exif, dimensions=(30, 60))
    data = decode_artwork(rotated)
    assert data.shape == (60, 30, 3) and data[0, 0, 2] > 175 and data[0, 0, 0] < 18
    gray = synthetic(tmp_path, "gray", mode="L", rgb=160)
    assert tuple(decode_artwork(gray)[0, 0]) == (160, 160, 160)
    alpha = synthetic(tmp_path, "alpha", ext="webp", mode="RGBA", rgb=(255, 8, 3, 0))
    assert tuple(decode_artwork(alpha)[0, 0]) == config.ARTWORK_PADDING_BGR
    jpeg = synthetic(tmp_path, "other_jpeg", ext="jpeg")
    assert decode_artwork(jpeg).shape == (180, 180, 3)


def test_fit_exact_dimensions_crop_permissions_and_contain(tmp_path):
    art = synthetic(tmp_path, "protected", size=(200, 200))
    pixels = decode_artwork(art)
    padded, method, retained = fit_artwork(pixels, 170, 200, policy="cover", crop_allowed=False)
    assert padded.shape == (200, 170, 3) and method == "contain" and retained == 1
    assert tuple(padded[0, 0]) == config.ARTWORK_PADDING_BGR
    assert tuple(padded[25, 10]) == (6, 41, 189)
    covered, method, retained = fit_artwork(pixels, 170, 200, policy="cover", crop_allowed=True)
    assert covered.shape == (200, 170, 3) and method == "cover" and retained == pytest.approx(0.85)
    _, method, _ = fit_artwork(pixels, 169, 200, policy="auto", crop_allowed=True)
    assert method == "contain"
    tiny, method, _ = fit_artwork(pixels, 1, 500, policy="cover", crop_allowed=True)
    assert tiny.shape == (500, 1, 3) and method == "contain" and not tiny.flags.writeable


def test_cache_hits_misses_byte_count_lru_and_oversized_file(tmp_path):
    small = [synthetic(tmp_path, f"tiny_{i}", size=(10, 10)) for i in range(3)]
    large = synthetic(tmp_path, "large", size=(20, 20))
    cache = DecodedCache(max_images=2, max_bytes=650)
    first = cache.get(small[0])
    cache.get(small[1])
    assert cache.get(small[0]) is first
    cache.get(small[2])
    cache.get(large)
    assert cache.stats.entries == 2 and cache.stats.bytes == 600 and cache.stats.evictions == 1
    before = cache.stats.misses
    cache.get(small[1])
    assert cache.stats.misses == before + 1 and cache.stats.bytes == 600
    count = DecodedCache(max_images=1, max_bytes=9000)
    count.get(small[0])
    count.get(small[1])
    assert count.stats.entries == 1 and count.stats.evictions == 1


def test_capture_input_uses_immutable_cached_composition_not_live_geometry(tmp_path):
    art = synthetic(tmp_path, "capture_album")
    bounds = Rectangle(12.4, 80.6, 192.7, 260.2)
    captured = Composition(bounds, bounds, bounds, (1280, 720), ("TL", "BR"))
    event = CaptureEvent(19, 12.0, captured, 1.5, "Square")
    manager = ArtworkManager(Inventory((art,), (), ()))
    prepared = manager.prepare_capture(event)
    assert prepared.target.capture_id == 19
    assert prepared.target.ratio == bounds.aspect_ratio
    assert prepared.pixels.shape == (179, 181, 3)
    with pytest.raises(AssetError):
        manager.prepare_asset(replace(art, identifier="outside"), 100, 100)


def test_all_personal_candidates_fail_without_development_fallback(tmp_path):
    from unittest.mock import Mock

    damaged = tuple(synthetic(tmp_path, f"broken_{index}", rgb=(index, 20, 100)) for index in range(7))
    original = synthetic(tmp_path, "fallback", category="originals")
    manager = ArtworkManager(Inventory(damaged, (original,), ()), seed=35)
    real_get = manager.cache.get
    def fetch(asset):
        if asset in damaged:
            raise AssetError("Synthetic read failure.")
        return real_get(asset)

    manager.cache.get = Mock(side_effect=fetch)
    target = ArtworkTarget.from_size(100, 100)
    assert manager.select_candidate(target) in damaged
    manager.cache.get.assert_not_called()
    with pytest.raises(PreparationUnavailable) as unavailable:
        manager.prepare(target)
    assert len(unavailable.value.failures) == len(damaged)
    assert manager.cache.get.call_count == len(damaged)
    assert not manager.available_families
    assert not manager.recent


def test_reveal_contains_even_when_asset_has_legacy_crop_flag(tmp_path):
    original = synthetic(tmp_path, "licensed", crop=True)
    manager = ArtworkManager(Inventory((original,), (), ()))
    assert manager.prepare_asset(original, 100, 105).method == "contain"


def test_image_input_size_and_empty_pixel_safety(tmp_path, monkeypatch):
    asset = synthetic(tmp_path, "large_test", size=(40, 40))
    monkeypatch.setattr(config, "ARTWORK_INPUT_MAX_PIXELS", 1000)
    with pytest.raises(AssetError, match="pixel limit"):
        decode_artwork(asset)
    with pytest.raises(AssetError, match="nonempty"):
        fit_artwork(np.empty((0, 1, 3), dtype=np.uint8), 10, 10, policy="contain", crop_allowed=False)


def test_near_orientation_boundary_does_not_starve_suitable_artwork(tmp_path):
    square = synthetic(tmp_path, "square", size=(115, 100))
    landscape = synthetic(tmp_path, "landscape", category="gaming", size=(116, 100))
    manager = ArtworkManager(Inventory((square, landscape), (), ()), seed=9)
    target = ArtworkTarget.from_size(115, 100)
    selected = set()
    for _ in range(12):
        prepared = manager.prepare(target)
        manager.commit_presented(prepared)
        selected.add(prepared.artwork)
    assert selected == {square}
