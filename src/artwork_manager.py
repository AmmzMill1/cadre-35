"""Offline ranking and transactional preparation of framed artwork."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite, log
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

import config
from src.artwork_images import DecodedCache, check_size, fit_artwork
from src.artwork_inventory import Artwork, Inventory
from src.geometry import classify_composition
from src.personal_library import COMPOSITION_CATEGORIES, PERSONAL_SOURCE
from tools.asset_catalog import AssetError

if TYPE_CHECKING:
    from src.state_machine import CaptureEvent


@dataclass(frozen=True, slots=True)
class ArtworkTarget:
    width: int
    height: int
    ratio: float
    orientation: str
    capture_id: int | None = None

    @classmethod
    def from_size(cls, width: int, height: int) -> "ArtworkTarget":
        check_size(width, height)
        ratio = width / height
        return cls(width, height, ratio, classify_ratio(ratio))

    @classmethod
    def from_capture(cls, event: "CaptureEvent") -> "ArtworkTarget":
        bounds = event.bounds
        if not all(isfinite(value) for value in (bounds.left, bounds.top, bounds.right, bounds.bottom)):
            raise AssetError("Captured bounds must be finite.")
        if bounds.width <= 0 or bounds.height <= 0:
            raise AssetError("Captured bounds must have positive dimensions.")
        width = max(1, round(bounds.right) - round(bounds.left))
        height = max(1, round(bounds.bottom) - round(bounds.top))
        check_size(width, height)
        ratio = bounds.aspect_ratio
        shape = classify_ratio(ratio)
        if shape != event.classification.casefold():
            raise AssetError("Captured classification disagrees with its geometry.")
        return cls(width, height, ratio, shape, event.capture_id)


def classify_ratio(ratio: float) -> str:
    if not isfinite(ratio) or ratio <= 0:
        raise AssetError("Aspect ratio must be finite and positive.")
    return classify_composition(ratio).casefold()


@dataclass(frozen=True, slots=True)
class RankedArtwork:
    artwork: Artwork
    distance: float


@dataclass(frozen=True, slots=True, eq=False)
class PreparedArtwork:
    artwork: Artwork
    target: ArtworkTarget
    method: str
    retained_fraction: float
    pixels: np.ndarray
    failures: tuple[str, ...]
    _owner: object = field(repr=False)
    _ticket: int = field(repr=False)


class PreparationUnavailable(AssetError):
    def __init__(self, failures: tuple[str, ...]):
        self.failures = failures
        message = "No eligible artwork could be prepared."
        super().__init__(message + (" " + " ".join(failures) if failures else ""))


class ArtworkManager:
    """Own a read-only inventory, decoded LRU, and bounded presented-art history."""

    def __init__(
        self, inventory: Inventory, *, seed: int | None = None, cache: DecodedCache | None = None,
        record: Callable[[str, float], None] | None = None, clock: Callable[[], float] = perf_counter,
    ):
        self.inventory = inventory
        self._record, self._clock = record, clock
        self.cache = cache if cache is not None else DecodedCache()
        self._rng = Random(seed)
        self._recent: deque[str] = deque(maxlen=config.RECENT_ARTWORK_HISTORY_SIZE)
        self._unusable: dict[Artwork, str] = {}
        self._pools = {
            family: tuple(asset for asset in inventory.eligible
                          if asset.source == PERSONAL_SOURCE and asset.category in categories)
            for family, categories in COMPOSITION_CATEGORIES.items()
        }
        self._remaining = {family: len(pool) for family, pool in self._pools.items()}
        self._owner = object()
        self._latest_ticket = self._committed_ticket = 0

    @property
    def recent(self) -> tuple[str, ...]:
        return tuple(self._recent)

    @property
    def available_families(self) -> frozenset[str]:
        return frozenset(family for family, count in self._remaining.items() if count)

    def rank(self, target: ArtworkTarget) -> list[RankedArtwork]:
        family = classify_ratio(target.ratio).title()
        target_log = log(target.ratio)
        ranked = []
        for asset in self._pools.get(family, ()):
            if asset not in self._unusable:
                width, height = asset.original_dimensions or (asset.width, asset.height)
                ranked.append(RankedArtwork(asset, abs(log(width / height) - target_log)))
        return sorted(ranked, key=lambda item: (item.distance, item.artwork.identifier))

    def select_candidate(self, target: ArtworkTarget) -> Artwork | None:
        """Choose eligible metadata without reading pixels or recording a presentation."""
        ranked = self.rank(target)
        return self._choose(ranked) if ranked else None

    def _choose(self, ranked: list[RankedArtwork]) -> Artwork:
        if self._recent and len(ranked) > 1:
            previous = self._recent[-1]
            ranked = [item for item in ranked if item.artwork.identifier != previous]
        close_limit = ranked[0].distance + log(config.ARTWORK_CLOSE_ASPECT_FACTOR)
        pool = [item for item in ranked if item.distance <= close_limit]
        if self._recent:
            fresh = [item for item in pool if item.artwork.identifier not in self._recent]
            if fresh:
                pool = fresh
            else:
                # When all choices were presented recently, select the least recently displayed one.
                last_shown = {identifier: index for index, identifier in enumerate(self._recent)}
                pool = [min(pool, key=lambda item: last_shown[item.artwork.identifier])]
        weights = [
            (0.5 + 0.5 * min(1, min(item.artwork.width, item.artwork.height) / config.ARTWORK_PREFERRED_MIN_SHORT_EDGE))
            / (1 + 4 * item.distance)
            for item in pool
        ]
        return self._rng.choices(pool, weights=weights, k=1)[0].artwork

    def _prepare(self, asset: Artwork, target: ArtworkTarget,
                 failures: tuple[str, ...]) -> PreparedArtwork:
        if asset not in self._pools.get(target.orientation.title(), ()):
            raise AssetError("Artwork is not in the approved inventory.")
        source = (self.cache.get(asset) if self._record is None
                  else self.cache.get(asset, record=self._record, clock=self._clock))
        started = self._clock() if self._record is not None else None
        try:
            pixels, method, fraction = fit_artwork(
                source, target.width, target.height, policy="contain", crop_allowed=False,
            )
        finally:
            if self._record is not None and started is not None:
                self._record("Artwork fit", self._clock() - started)
        self._latest_ticket += 1
        return PreparedArtwork(asset, target, method, fraction, pixels, failures, self._owner, self._latest_ticket)

    def prepare_asset(self, artwork: Artwork, width: int, height: int) -> PreparedArtwork:
        return self._prepare(artwork, ArtworkTarget.from_size(width, height), ())

    def prepare_capture(self, event: "CaptureEvent") -> PreparedArtwork:
        return self.prepare(ArtworkTarget.from_capture(event))

    def prepare(self, target: ArtworkTarget) -> PreparedArtwork:
        check_size(target.width, target.height)
        if classify_ratio(target.ratio) != target.orientation:
            raise AssetError("Invalid artwork orientation.")
        started = self._clock() if self._record is not None else None
        ranked = self.rank(target)
        if self._record is not None and started is not None:
            self._record("Artwork selection ranking", self._clock() - started)
        failures = []
        while ranked:
            started = self._clock() if self._record is not None else None
            asset = self._choose(ranked)
            if self._record is not None and started is not None:
                self._record("Artwork selection draw", self._clock() - started)
            try:
                return self._prepare(asset, target, tuple(failures))
            except AssetError as error:
                self._unusable[asset] = str(error)
                self._remaining[target.orientation.title()] -= 1
                failures.append(f"{asset.identifier}: {error}")
                ranked = [item for item in ranked if item.artwork != asset]
        raise PreparationUnavailable(tuple(failures))

    def commit_presented(self, prepared: PreparedArtwork) -> None:
        """Commit a prepared result once after successful presentation by a caller."""
        if (prepared._owner is not self._owner or prepared._ticket != self._latest_ticket
                or prepared._ticket <= self._committed_ticket):
            raise AssetError("Artwork presentation ticket is stale, already committed or belongs to another manager.")
        self._recent.append(prepared.artwork.identifier)
        self._committed_ticket = prepared._ticket
