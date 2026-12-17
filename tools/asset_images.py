"""Validate and prepare local image data for the acquisition tools."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageCms, ImageOps

import config
from tools.asset_catalog import AssetError

IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_limited(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise AssetError("Local file is empty or exceeds the byte limit.")
    return data


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def orientation(width: int, height: int) -> str:
    ratio = width / height
    if ratio < config.PORTRAIT_RATIO_THRESHOLD:
        return "portrait"
    if ratio <= config.LANDSCAPE_RATIO_THRESHOLD:
        return "square"
    return "landscape"


@dataclass(frozen=True)
class PreparedImage:
    content: bytes
    source_sha256: str
    width: int
    height: int
    original_dimensions: tuple[int, int] | None = None
    perceptual_hash: str | None = None

    def metadata(self) -> dict:
        metadata = {
            "width": self.width,
            "height": self.height,
            "aspect_ratio": self.width / self.height,
            "orientation": orientation(self.width, self.height),
            "source_sha256": self.source_sha256,
            "sha256": sha256(self.content),
            "bytes": len(self.content),
            "quality_warning": (
                "Short edge is below the preferred resolution."
                if min(self.width, self.height) < config.ARTWORK_PREFERRED_MIN_SHORT_EDGE else None
            ),
        }
        if self.original_dimensions:
            metadata["original_width"], metadata["original_height"] = self.original_dimensions
        if self.perceptual_hash:
            metadata["perceptual_hash"] = self.perceptual_hash
        return metadata


def decode_image(content: bytes) -> Image.Image:
    if not content or len(content) > config.ARTWORK_INPUT_MAX_BYTES:
        raise AssetError("Image is empty or exceeds the byte limit.")
    try:
        with Image.open(BytesIO(content)) as candidate:
            if candidate.format not in IMAGE_FORMATS:
                raise AssetError("Image format must be JPEG, PNG or WebP.")
            if not (0 < candidate.width * candidate.height <= config.ARTWORK_INPUT_MAX_PIXELS):
                raise AssetError("Image dimensions exceed the safe pixel limit.")
            if getattr(candidate, "n_frames", 1) != 1:
                raise AssetError("Animated files are outside the still artwork collection.")
            candidate.verify()
        with Image.open(BytesIO(content)) as candidate:
            return ImageOps.exif_transpose(candidate)
    except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError, TypeError):
        raise AssetError("Image is corrupt or unsafe to decode.") from None


def prepare_image(content: bytes) -> PreparedImage:
    with decode_image(content) as decoded:
        alpha = decoded.convert("RGBA").getchannel("A") if decoded.has_transparency_data else None
        profile = decoded.info.get("icc_profile")
        if profile:
            try:
                color = decoded if decoded.mode in ("RGB", "L", "CMYK", "LAB") else decoded.convert("RGB")
                image = ImageCms.profileToProfile(
                    color, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB",
                )
            except (OSError, ValueError, ImageCms.PyCMSError):
                raise AssetError("The embedded color profile could not be converted to sRGB.") from None
        else:
            image = decoded.convert("RGB")
        if alpha is not None:
            image.putalpha(alpha)
        image.thumbnail((config.ARTWORK_MAX_LONG_EDGE,) * 2, Image.Resampling.LANCZOS)
        image.info.clear()
        output = BytesIO()
        image.save(output, format="PNG")
        sample = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
        signature = sum(
            (sample[row * 9 + col] > sample[row * 9 + col + 1]) << (row * 8 + col)
            for row in range(8) for col in range(8)
        )
        return PreparedImage(output.getvalue(), sha256(content), *image.size, decoded.size, f"{signature:016x}")
