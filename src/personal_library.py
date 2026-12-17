"""Local storage contract for user-supplied artwork."""

from pathlib import Path
import re

from tools.asset_catalog import AssetError, read_json

PERSONAL_DIRECTORY = Path("manual_artwork") / "personal_library"
PERSONAL_INDEX = PERSONAL_DIRECTORY / "index.json"
PERSONAL_SOURCE = "personal_local"
PERSONAL_STATUS = "personal_import"
PERSONAL_CATEGORIES = {
    "albums": "album_cover",
    "movies": "movie_poster",
    "television": "television_poster",
}
COMPOSITION_CATEGORIES = {"Square": ("albums",), "Portrait": ("movies", "television")}
ARTWORK_DIGEST = re.compile(r"[a-f0-9]{64}")


def artwork_hashes(records: list) -> dict[str, str]:
    """Index recorded originals and prepared bytes, including staged provider files."""
    hashes = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row.get("local_path"):
            continue
        for key in ("sha256", "source_sha256"):
            value = row.get(key)
            if isinstance(value, str) and ARTWORK_DIGEST.fullmatch(value):
                hashes.setdefault(value, row["id"])
    return hashes


def personal_image_path(digest: str) -> Path:
    if not ARTWORK_DIGEST.fullmatch(digest):
        raise AssetError("Invalid Personal Library image digest.")
    return PERSONAL_DIRECTORY / "images" / f"personal_{digest}.png"


def read_personal_index(root: Path) -> list:
    path = root / PERSONAL_INDEX
    if path.resolve() != path:
        raise AssetError("Personal Library index path was redirected.")
    if not path.exists():
        return []
    document = read_json(path)
    records = document.get("entries")
    if document.get("schema_version") != "1.0" or not isinstance(records, list):
        raise AssetError("Unsupported Personal Library index schema.")
    return records
