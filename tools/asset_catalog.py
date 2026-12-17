"""Parse the requested artwork catalog without changing its contents."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re

CATEGORIES = {
    "albums": ({"album_cover"}, {"itunes"}),
    "movies": ({"movie_poster"}, {"tmdb"}),
    "cinematic": ({"specific_scene", "film_backdrop"}, {"tmdb"}),
    "fine_art": ({"fine_art"}, {"wikimedia_commons", "art_institute_of_chicago"}),
    "space": ({"space_image"}, {"nasa", "wikimedia_commons"}),
    "landscape": ({"landscape_photo"}, {"wikimedia_commons"}),
    "anime": ({"anime_artwork"}, {"jikan", "official_publisher"}),
    "gaming": ({"game_artwork"}, {"official_publisher_or_steam", "official_publisher"}),
}
ORIENTATIONS = {"square", "portrait", "landscape", "mixed"}
IDENTIFIER = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*\Z")
WINDOWS_DEVICES = {"con", "prn", "aux", "nul"} | {
    f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(10)
}


class AssetError(ValueError):
    """A safe, actionable asset validation error."""


@dataclass(frozen=True)
class Entry:
    id: str
    title: str
    category: str
    artwork_type: str
    preferred_source: str
    search_query: str
    expected_orientation: str
    manual_review: bool
    creator: str | None = None
    year: int | None = None
    notes: str | None = None
    external_id: int | str | None = None
    rights_status: str | None = None


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        raise AssetError(f"Could not read valid JSON from {path.name}.") from None
    if not isinstance(value, dict):
        raise AssetError(f"Expected a JSON object in {path.name}.")
    return value


def valid_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_catalog(path: Path) -> list[Entry]:
    data = read_json(path)
    if data.get("schema_version") != "1.0" or data.get("project") != "CADRE / 35":
        raise AssetError("Unsupported artwork catalog schema or project.")
    if not isinstance(data.get("entries"), list) or not data["entries"]:
        raise AssetError("The artwork catalog must have a nonempty entries array.")
    entries = []
    seen = set()
    required = (
        "id", "title", "category", "artwork_type", "preferred_source", "search_query",
        "expected_orientation",
    )
    for position, row in enumerate(data["entries"], 1):
        label = f"Catalog entry {position}"
        if not isinstance(row, dict) or any(not valid_text(row.get(key)) for key in required):
            raise AssetError(f"{label} has missing or invalid required text.")
        identifier = row["id"]
        if len(identifier) > 120 or not IDENTIFIER.fullmatch(identifier) or identifier in WINDOWS_DEVICES:
            raise AssetError(f"{label} has an unsafe identifier.")
        if identifier in seen:
            raise AssetError(f"{label} repeats artwork identifier {identifier}.")
        seen.add(identifier)
        types, sources = CATEGORIES.get(row["category"], ((), ()))
        if row["artwork_type"] not in types or row["preferred_source"] not in sources:
            raise AssetError(f"{label} has an invalid category, artwork type or source.")
        if row["expected_orientation"] not in ORIENTATIONS or type(row.get("manual_review")) is not bool:
            raise AssetError(f"{label} has invalid orientation or manual review metadata.")
        for key in ("creator", "notes", "rights_status"):
            if row.get(key) is not None and not valid_text(row[key]):
                raise AssetError(f"{label} has invalid optional {key} metadata.")
        year = row.get("year")
        if year is not None and (type(year) is not int or not 1 <= year <= 9999):
            raise AssetError(f"{label} has an invalid year.")
        external_id = row.get("external_id")
        if external_id is not None and not (
            (type(external_id) is int and external_id > 0) or valid_text(external_id)
        ):
            raise AssetError(f"{label} has an invalid external identifier.")
        entries.append(Entry(**{key: row.get(key) for key in Entry.__dataclass_fields__}))
    expected = dict(Counter(entry.category for entry in entries))
    declared = data.get("category_counts")
    if (
        type(data.get("total_entries")) is not int or data["total_entries"] != len(entries)
        or not isinstance(declared, dict) or any(type(count) is not int for count in declared.values())
        or declared != expected
    ):
        raise AssetError("Catalog totals do not match its entries.")
    return entries
