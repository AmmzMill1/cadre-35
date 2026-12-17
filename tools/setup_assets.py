"""Prepare original development placeholders and the official Hand Landmarker model."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile
import zlib

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw
import requests

import config
from tools.asset_catalog import AssetError
from tools.asset_http import HttpClient
from tools.asset_images import atomic_write, decode_image, read_limited, sha256
from tools.artwork_sources import MODEL_URL

PLACEHOLDERS = {
    "square": ((768, 768), ("#171723", "#d37f65", "#f4d6aa")),
    "portrait": ((720, 960), ("#142327", "#509f92", "#cee7cc")),
    "landscape": ((1080, 640), ("#1b2035", "#697cbd", "#e1dff7")),
}


def placeholder_image(size: tuple[int, int], palette: tuple[str, str, str]) -> bytes:
    width, height = size
    background, accent, highlight = palette
    with Image.new("RGB", size, background) as image:
        draw = ImageDraw.Draw(image)
        draw.polygon(
            [(0, height * 3 // 4), (width, height // 5), (width, height), (0, height)], fill=accent,
        )
        radius = min(size) // 5
        x, y = width * 3 // 5, height * 2 // 5
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=highlight)
        margin = min(size) // 14
        draw.rectangle((margin, margin, width - margin, height - margin), outline=highlight, width=3)
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()


def prepare_placeholders(directory: Path, *, check: bool = False) -> None:
    for name, (size, palette) in PLACEHOLDERS.items():
        path = directory / f"cadre_{name}.png"
        expected = placeholder_image(size, palette)
        if not path.exists():
            if check:
                raise AssetError(f"Missing {name} placeholder. Run setup_assets.py.")
            atomic_write(path, expected)
        if read_limited(path, config.ARTWORK_INPUT_MAX_BYTES) != expected:
            raise AssetError(f"The existing {name} placeholder differs from the original. Move it before rerunning setup.")
        with decode_image(expected) as decoded:
            if decoded.size != size:
                raise AssetError("Placeholder dimensions failed validation.")
        print(f"{name} placeholder verified ({size[0]} x {size[1]}).", flush=True)


def verify_model(content: bytes) -> None:
    expected = {"hand_detector.tflite", "hand_landmarks_detector.tflite"}
    try:
        with ZipFile(BytesIO(content)) as bundle:
            members = bundle.infolist()
            names = {member.filename for member in members}
            if (
                len(names) != len(members) or not expected.issubset(names)
                or sum(member.file_size for member in members) > config.MODEL_MAX_BYTES
                or bundle.testzip() is not None
            ):
                raise AssetError("The file is not an intact Hand Landmarker model bundle.")
    except (BadZipFile, OSError, RuntimeError, NotImplementedError, zlib.error):
        raise AssetError("The file is not an intact Hand Landmarker model bundle.") from None

    import mediapipe as mp
    import numpy as np

    vision = mp.tasks.vision
    try:
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=content, delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.MAX_HANDS,
        )
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), dtype=np.uint8))
        with vision.HandLandmarker.create_from_options(options) as model:
            model.detect_for_video(frame, 0)
    except (OSError, RuntimeError, ValueError) as error:
        raise AssetError("Hand Landmarker failed the local MediaPipe VIDEO compatibility check.") from error


def prepare_model(path: Path, http: HttpClient | None = None) -> str:
    if path.exists():
        content = read_limited(path, config.MODEL_MAX_BYTES)
        verify_model(content)
        return f"Existing Hand Landmarker verified with MediaPipe VIDEO mode. SHA-256 {sha256(content)}."
    if http is None:
        raise AssetError("Hand Landmarker model is missing. Run setup_assets.py with internet access.")
    content = http.get(MODEL_URL, config.MODEL_MAX_BYTES)
    verify_model(content)
    atomic_write(path, content)
    return f"Official Hand Landmarker downloaded and verified with MediaPipe VIDEO mode. SHA-256 {sha256(content)}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--placeholders-only", action="store_true", help="Prepare placeholders offline.")
    mode.add_argument("--check", action="store_true", help="Verify existing placeholders and model offline.")
    arguments = parser.parse_args(argv)
    try:
        prepare_placeholders(config.PLACEHOLDER_DIRECTORY, check=arguments.check)
        if arguments.check:
            print(prepare_model(config.MODEL_PATH))
        elif not arguments.placeholders_only:
            with requests.Session() as session:
                print(prepare_model(config.MODEL_PATH, HttpClient(session)))
        return 0
    except AssetError as error:
        print(f"Asset setup: {error}", file=sys.stderr)
    except OSError:
        print("Asset setup could not access the local asset files.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
