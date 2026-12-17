"""Offline Personal Library imports and capture integration."""

import json
from unittest.mock import Mock

from PIL import Image
import pytest
import requests

import config
from src.application import run
from src.artwork_images import decode_artwork
from src.artwork_inventory import load_inventory
from src.personal_library import PERSONAL_INDEX, PERSONAL_SOURCE, read_personal_index
from test_artwork_integration import rig
from tools.asset_catalog import AssetError
from tools.asset_images import sha256
from tools.import_personal_artwork import import_images


def create_image(path, size=(600, 600), color=(240, 20, 9)):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", size, color) as image:
        image.save(path)
    return path


@pytest.mark.parametrize("category", ["albums", "movies", "television"])
def test_personal_art_uses_offline_inventory_without_authorization(tmp_path, monkeypatch, category):
    monkeypatch.setattr(requests.Session, "get", Mock(side_effect=AssertionError("Network request")))
    original = create_image(tmp_path / "imports" / "sample.jpg", (1500, 900))
    before = sha256(original.read_bytes())
    assert import_images(tmp_path, [original.parent], category)["imported"] == 1
    asset, = load_inventory(tmp_path).eligible
    assert asset.category == category and asset.source == PERSONAL_SOURCE
    assert asset.rights_status == "unverified_personal" and asset.license_reference is None
    assert asset.original_dimensions == (1500, 900) and not asset.crop_allowed
    assert decode_artwork(asset).shape == (648, 1080, 3)
    assert sha256(original.read_bytes()) == before
    assert import_images(tmp_path, [original], category)["duplicate"] == 1


def test_import_protects_managed_and_staged_provider_bytes(tmp_path):
    original = create_image(tmp_path / "assets" / "artwork_review" / "cinematic" / "staged.jpg")
    copied = tmp_path / "copied.jpg"
    copied.write_bytes(original.read_bytes())
    manifest = tmp_path / "assets/artwork_manifest.json"
    manifest.write_text(json.dumps({"schema_version": "1.0", "entries": [{
        "id": "staged", "status": "manual_review", "local_path": original.relative_to(tmp_path).as_posix(),
        "source_sha256": sha256(copied.read_bytes()),
    }]}), encoding="utf-8")
    before = manifest.read_bytes()
    assert import_images(tmp_path, [original, copied], "movies")["failed"] == 2
    assert original.is_file() and manifest.read_bytes() == before
    assert load_inventory(tmp_path).eligible == ()


def test_obsolete_categories_are_excluded_without_deleting_private_files(tmp_path):
    original = create_image(tmp_path / "cover.png")
    assert import_images(tmp_path, [original], "albums")["imported"] == 1
    rows = read_personal_index(tmp_path)
    rows[0]["category"] = "cinematic"
    index = tmp_path / PERSONAL_INDEX
    index.write_text(json.dumps({"schema_version": "1.0", "entries": rows}), encoding="utf-8")
    assert not load_inventory(tmp_path).eligible
    assert (tmp_path / rows[0]["local_path"]).is_file()
    with pytest.raises(AssetError):
        import_images(tmp_path, [original], "fine_art")


def test_invalid_inputs_and_integrity_checks_do_not_break_other_imports(tmp_path, monkeypatch):
    good = create_image(tmp_path / "good.webp", (15, 20))
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"invalid image")
    big = create_image(tmp_path / "big.png", (600, 600))
    monkeypatch.setattr(config, "ARTWORK_INPUT_MAX_PIXELS", 500)
    assert import_images(tmp_path, [good, bad, big], "albums") == {"imported": 1, "failed": 2}
    asset, = load_inventory(tmp_path).eligible
    asset.path.write_bytes(b"tampered")
    with pytest.raises(AssetError, match="differ"):
        decode_artwork(asset)
    index = tmp_path / PERSONAL_INDEX
    rows = read_personal_index(tmp_path)
    rows[0]["local_path"] = good.name
    index.write_text(json.dumps({"schema_version": "1.0", "entries": rows}), encoding="utf-8")
    assert load_inventory(tmp_path).eligible == ()


def test_personal_image_reveals_and_persists_in_normal_native_loop(tmp_path, monkeypatch):
    image = create_image(tmp_path / "cover.png", color=(240, 20, 9))
    assert import_images(tmp_path, [image], "albums")["imported"] == 1
    poses = {i: ((210, 180), (550, 480)) for i in range(15)}
    data = rig(monkeypatch, tmp_path, poses, {0: ord("d"), 17: ord("q")})
    monkeypatch.setattr("src.application.load_inventory", lambda: load_inventory(tmp_path))
    run(config.CameraSettings(), clock=data["clock"])
    identifier = read_personal_index(tmp_path)[0]["id"]
    assert data["prepared_at"] == [13]
    assert data["samples"][12][0] == (12, 12, 12)
    assert data["samples"][13][0] == (13, 13, 13)
    assert data["samples"][15][0] == data["samples"][16][0] == (9, 20, 240)
    assert data["initialized"][0].recent == (identifier,)
