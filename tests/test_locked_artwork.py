"""Static snapshot, BGR compositing and transactional presentation tests."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from src.artwork_inventory import Inventory
from src.artwork_manager import ArtworkManager
from src.geometry import Rectangle
from src.locked_artwork import ArtworkReveal, LockedArtwork, composite_artwork
from src.stability import Composition
from src.state_machine import CaptureEvent
from test_artwork_runtime import synthetic
from tools.asset_catalog import AssetError


def event(bounds=Rectangle(2, 3, 6, 7), *, size=(12, 12), identifier=1):
    geometry = Composition(bounds, bounds, bounds, size, ("TL", "BR"))
    return CaptureEvent(identifier, 2.0, geometry, 1.5, bounds.composition)


def test_locked_bgr_pixels_and_opaque_exact_exclusive_bounds(tmp_path):
    # A grayscale background exposes accidental padding transparency and channel swaps.
    square = synthetic(tmp_path, "red", size=(4, 4), rgb=(250, 21, 7))
    manager = ArtworkManager(Inventory((square,), (), ()))
    capture = event(Rectangle(2.2, 2.8, 6.2, 7.1))
    prepared = manager.prepare_capture(capture)
    lock = LockedArtwork.from_capture(capture, prepared)
    image = np.full((12, 12, 3), 91, dtype=np.uint8)
    assert composite_artwork(image, lock)
    expected = np.full_like(image, 91)
    expected[3:7, 2:6] = (7, 21, 250)
    np.testing.assert_array_equal(image, expected)
    assert not lock.prepared.pixels.flags.writeable
    with pytest.raises(FrozenInstanceError):
        lock.origin = (0, 0)


def test_compositing_clips_after_resolution_change_without_scaling_or_negative_indexing(tmp_path):
    art = synthetic(tmp_path, "pixels", size=(4, 4))
    capture = event(Rectangle(7, 7, 11, 11))
    manager = ArtworkManager(Inventory((art,), (), ()))
    ready = manager.prepare_capture(capture)
    grid = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    lock = LockedArtwork.from_capture(capture, replace(ready, pixels=grid))
    smaller = np.full((9, 10, 3), 87, dtype=np.uint8)
    assert composite_artwork(smaller, lock)
    np.testing.assert_array_equal(smaller[7:9, 7:10], grid[:2, :3])
    negative = replace(lock, origin=(-2, -1))
    assert composite_artwork(smaller, negative)
    np.testing.assert_array_equal(smaller[:3, :2], grid[1:, 2:])
    before = smaller.copy()
    assert not composite_artwork(smaller, replace(lock, origin=(500, 500)))
    np.testing.assert_array_equal(smaller, before)


def test_candidate_validation_rejects_incorrect_pixels_or_dimensions(tmp_path):
    art = synthetic(tmp_path, "pixels", size=(4, 4))
    manager = ArtworkManager(Inventory((art,), (), ()))
    capture = event()
    ready = manager.prepare_capture(capture)
    with pytest.raises(AssetError, match="BGR"):
        LockedArtwork.from_capture(capture, replace(ready, pixels=np.zeros((4, 4, 4), dtype=np.uint8)))
    with pytest.raises(AssetError, match="geometry"):
        LockedArtwork.from_capture(replace(capture, capture_id=9), ready)
    with pytest.raises(AssetError, match="geometry"):
        LockedArtwork.from_capture(event(Rectangle(3, 2, 3, 8)), ready)


def test_failed_replacement_keeps_old_lock_and_history_and_reset_preserves_cache(tmp_path, monkeypatch):
    art = synthetic(tmp_path, "asset", size=(4, 4))
    manager = ArtworkManager(Inventory((art,), (), ()))
    now = 2.0
    reveal = ArtworkReveal(manager, clock=lambda: now)
    frame = np.zeros((12, 12, 3), dtype=np.uint8)
    old = reveal.prepare(event(), (12, 12))
    assert reveal.draw(frame, old) is old
    assert reveal.locked is None and reveal.feedback() is None and not manager.recent
    reveal.submitted(old, now)
    assert reveal.feedback() == "Revealed" and manager.recent == ("asset",)
    now += 0.5
    assert reveal.feedback() is None
    def fail(_):
        raise AssetError("Failed controlled test")
    monkeypatch.setattr(manager, "prepare_capture", fail)
    assert reveal.prepare(event(Rectangle(6, 6, 10, 10), identifier=2), (12, 12)) is None
    frame.fill(0)
    assert reveal.draw(frame, None) is None
    assert tuple(frame[3, 2]) == (6, 41, 189) and not frame[9, 9].any()
    assert reveal.locked is old and reveal.feedback() == "Artwork unavailable"
    assert reveal.presented == reveal.failed == 1 and manager.recent == ("asset",)
    reveal.reset()
    assert reveal.locked is None and reveal.feedback() is None
    assert manager.cache.stats.entries == 1


@pytest.mark.parametrize("position", [(2, 3), (4, 5), (7, 7)])
def test_replacement_draws_only_new_lock_on_each_fresh_camera_frame(tmp_path, position):
    art = synthetic(tmp_path, "item", size=(4, 4))
    manager = ArtworkManager(Inventory((art,), (), ()))
    now = 3.0
    reveal = ArtworkReveal(manager, clock=lambda: now)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    first = reveal.prepare(event(), (12, 12))
    reveal.submitted(reveal.draw(image, first), 3.0)
    x, y = position
    second = reveal.prepare(event(Rectangle(x, y, x + 3, y + 3), identifier=2), (12, 12))
    assert reveal.locked is first
    now = 4.0
    image.fill(72)
    reveal.submitted(reveal.draw(image, second), 4.0)
    image.fill(72)
    now = 4.2
    reveal.draw(image, None)
    expected = np.full_like(image, 72)
    expected[y:y + 3, x:x + 3] = second.prepared.pixels
    np.testing.assert_array_equal(image, expected)
    assert reveal.locked is second and manager.cache.stats.hits == 1


def test_unviewable_candidate_keeps_old_lock(tmp_path):
    art = synthetic(tmp_path, "asset", size=(4, 4))
    manager = ArtworkManager(Inventory((art,), (), ()))
    reveal = ArtworkReveal(manager)
    first = reveal.prepare(event(), (12, 12))
    frame = np.zeros((12, 12, 3), dtype=np.uint8)
    reveal.submitted(reveal.draw(frame, first), 1.0)
    new = replace(reveal.prepare(event(Rectangle(6, 6, 10, 10), identifier=2), (12, 12)), origin=(20, 20))
    frame.fill(0)
    assert reveal.draw(frame, new) is None
    assert reveal.locked is first and reveal.failed == 1
    assert not frame[9, 9].any() and frame[4, 4].any()
    assert manager.recent == ("asset",)
