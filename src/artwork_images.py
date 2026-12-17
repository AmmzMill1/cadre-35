"""Verified BGR decoding, proportionate fitting, and bounded decoded-image caching."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
from PIL import Image

import config
from src.artwork_inventory import Artwork
from tools.asset_catalog import AssetError
from tools.asset_images import decode_image, read_limited, sha256

FitPolicy = Literal["auto", "contain", "cover"]


def check_size(width: int, height: int) -> None:
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or width * height > config.ARTWORK_INPUT_MAX_PIXELS):
        raise AssetError("Target must have positive integer dimensions within the artwork pixel limit.")


def decode_artwork(asset: Artwork) -> np.ndarray:
    try:
        if asset.path.resolve() != asset.path:
            raise AssetError("Artwork path was redirected.")
        data = read_limited(asset.path, config.ARTWORK_INPUT_MAX_BYTES)
        if sha256(data) != asset.sha256:
            raise AssetError("Artwork bytes differ from the validated file.")
        with decode_image(data) as image:
            if image.size != (asset.width, asset.height):
                raise AssetError("Decoded dimensions differ from validated metadata.")
            if image.has_transparency_data:
                with image.convert("RGBA") as rgba, Image.new("RGBA", image.size, (*config.ARTWORK_PADDING_BGR[::-1], 255)) as matte:
                    matte.alpha_composite(rgba)
                    with matte.convert("RGB") as rgb:
                        pixels = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
            else:
                with image.convert("RGB") as rgb:
                    pixels = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (OSError, RuntimeError, cv2.error) as error:
        raise AssetError("Could not read or convert local artwork.") from error
    pixels.setflags(write=False)
    return pixels


@dataclass(frozen=True, slots=True)
class CacheStats:
    entries: int
    bytes: int
    hits: int
    misses: int
    evictions: int


class DecodedCache:
    def __init__(self, max_images: int = config.ARTWORK_CACHE_MAX_IMAGES, max_bytes: int = config.ARTWORK_CACHE_MAX_BYTES):
        if max_images < 0 or max_bytes < 0:
            raise ValueError("Cache limits must be nonnegative.")
        self._max_images, self._max_bytes = max_images, max_bytes
        self._images: OrderedDict[Artwork, np.ndarray] = OrderedDict()
        self._bytes = self._hits = self._misses = self._evictions = 0

    @property
    def stats(self) -> CacheStats:
        return CacheStats(len(self._images), self._bytes, self._hits, self._misses, self._evictions)

    def get(
        self, artwork: Artwork, *, record: Callable[[str, float], None] | None = None,
        clock: Callable[[], float] = perf_counter,
    ) -> np.ndarray:
        started = clock() if record is not None else None
        if artwork in self._images:
            self._hits += 1
            self._images.move_to_end(artwork)
            pixels = self._images[artwork]
            if record is not None and started is not None:
                record("Artwork warm-cache retrieval", clock() - started)
            return pixels
        self._misses += 1
        try:
            pixels = decode_artwork(artwork)
        finally:
            if record is not None and started is not None:
                record("Artwork cold decode and verification", clock() - started)
        if self._max_images == 0 or pixels.nbytes > self._max_bytes:
            return pixels
        while len(self._images) >= self._max_images or self._bytes + pixels.nbytes > self._max_bytes:
            _, old = self._images.popitem(last=False)
            self._bytes -= old.nbytes
            self._evictions += 1
        self._images[artwork] = pixels
        self._bytes += pixels.nbytes
        return pixels


def retained_fraction(source_ratio: float, target_ratio: float) -> float:
    return min(source_ratio, target_ratio) / max(source_ratio, target_ratio)


def fit_artwork(
    pixels: np.ndarray, width: int, height: int, *, policy: FitPolicy, crop_allowed: bool,
) -> tuple[np.ndarray, Literal["contain", "cover"], float]:
    check_size(width, height)
    if policy not in ("auto", "contain", "cover"):
        raise AssetError("Unknown artwork fitting policy.")
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8 or not pixels.size:
        raise AssetError("Artwork pixels must be a nonempty 8-bit BGR image.")
    source_h, source_w = pixels.shape[:2]
    fraction = retained_fraction(source_w / source_h, width / height)
    cover = policy != "contain" and crop_allowed and fraction + 1e-12 >= config.MIN_COVER_RETAINED_FRACTION
    scale = (max if cover else min)(width / source_w, height / source_h)
    resized_w = max(1, round(source_w * scale))
    resized_h = max(1, round(source_h * scale))
    if cover:
        resized_w, resized_h = max(width, resized_w), max(height, resized_h)
    else:
        resized_w, resized_h = min(width, resized_w), min(height, resized_h)
    if cover:
        fraction = min(fraction, width * height / (resized_w * resized_h))
    if (resized_w * resized_h > config.ARTWORK_INPUT_MAX_PIXELS
            or (cover and fraction + 1e-12 < config.MIN_COVER_RETAINED_FRACTION)):
        # Cover can require a larger temporary image than the target. Use contain at the safety limit.
        return fit_artwork(pixels, width, height, policy="contain", crop_allowed=False)
    if (resized_w, resized_h) == (source_w, source_h):
        resized = pixels
    else:
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        try:
            resized = cv2.resize(pixels, (resized_w, resized_h), interpolation=interpolation)
        except cv2.error as error:
            raise AssetError("Could not resize artwork within the target bounds.") from error
    if cover:
        x, y = (resized_w - width) // 2, (resized_h - height) // 2
        result = resized[y:y + height, x:x + width].copy()
    elif (resized_w, resized_h) == (width, height):
        result = resized.view()
    else:
        result = np.empty((height, width, 3), dtype=np.uint8)
        result[:] = config.ARTWORK_PADDING_BGR
        x, y = (width - resized_w) // 2, (height - resized_h) // 2
        result[y:y + resized_h, x:x + resized_w] = resized
    result.setflags(write=False)
    return result, "cover" if cover else "contain", fraction if cover else 1.0
