"""Build a catalog-based COV search queue and audit the local album inventory."""

import argparse
from pathlib import Path
import sys
from urllib.parse import quote, urlencode

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.artwork_images import decode_artwork
from src.artwork_inventory import load_archived_inventory
from tools.artwork_manifest import Manifest
from tools.asset_catalog import AssetError, load_catalog
from tools.asset_images import atomic_write
from tools.manual_albums import load_review, reviewed_entry, scan_albums

COV_URL = "https://covers.musichoarders.xyz/"


def search_url(artist: str, album: str) -> str:
    return COV_URL + "?" + urlencode({"artist": artist, "album": album}, quote_via=quote)


def report(root: Path, catalog_path: Path, manifest_path: Path) -> str:
    inventory = load_archived_inventory(root, manifest_path=manifest_path, catalog_path=catalog_path)
    manifest = Manifest(root, manifest_path, load_catalog(catalog_path))
    eligible = set()
    warnings = []
    for artwork in inventory.eligible:
        if artwork.category == "albums":
            try:
                decode_artwork(artwork)
            except AssetError as error:
                warnings.append(f"{artwork.identifier} — {error}")
            else:
                eligible.add(artwork.identifier)
    review_path = root / "manual_artwork" / "album-review.json"
    rows = load_review(review_path) if review_path.is_file() else {}
    originals = scan_albums(manifest) if (root / 'manual_artwork' / 'albums').exists() else []
    staged = {}
    supplements = {}
    for current in originals:
        if current.get("state") not in {"review", "imported"}:
            continue
        prior = rows.get(current["file"].casefold(), {})
        valid_review = prior.get("source_sha256") == current.get("source_sha256")
        review = prior if valid_review else current
        try:
            entry = reviewed_entry(manifest, review)
        except AssetError:
            continue
        staged[entry.id] = current["file"]
        if entry.id not in manifest.catalog:
            supplements[entry.id] = entry
    authorized = sum(
        row.get("state") in {"review", "imported"}
        and prior["authorized"]
        and row["source_sha256"] == prior.get("source_sha256")
        for row in originals
        if (prior := rows.get(row["file"].casefold()))
    )
    manifest_validated = sum(row["status"] == "validated" and row["category"] == "albums"
                             for row in manifest.records.values())
    albums = [entry for entry in manifest.catalog.values() if entry.category == "albums" and entry.id not in eligible]
    columns = ('| Artist | Album | COV | Suggested save name | Existing local original |',
               '|---|---|---|---|---|')
    lines = [
        "# Music Hoarders COV album search queue", "",
        f"- Local source files staged: {len(originals)}",
        f"- Local source files technically validated and unique in the scan: "
        f"{sum(row.get('state') in {'review', 'imported'} for row in originals)}",
        f"- Current source files with explicit review authorization: {authorized}",
        f"- Validated album manifest records: {manifest_validated}",
        f"- Runtime-eligible album covers verified by decoding: {len(eligible)}",
        "", f"## Missing manifest catalog albums ({len(albums)})", "",
        *columns,
    ]

    def add_row(entry):
        artist = entry.creator or ""
        title = entry.title.replace("|", "\\|")
        artist_label = artist.replace("|", "\\|")
        lines.append(f"| {artist_label} | {title} | [Search]({search_url(artist, entry.title)}) "
                     f"| `{entry.id}` + original extension | {staged.get(entry.id, '—')} |")

    for entry in albums:
        add_row(entry)
    if supplements:
        lines.extend(("", "## Supplemental albums already identified in local review", "", *columns))
        for entry in supplements.values():
            add_row(entry)
    lines.extend(("", "Choose the static front cover for the exact intended release. Target both sides at 600 px or more, "
                  "preferably 1,000 px or more. Keep the original extension and save permitted originals in "
                  "`manual_artwork/albums/`. Existing local originals can go directly to authorization review.", "",
                  "Record the underlying provider, exact release and permission evidence in the review JSON. "
                  "See the [batch workflow](README.md#phase-09a-album-cover-discovery)."))
    if warnings:
        lines.extend(("", "## Runtime verification issues", "", *(f"- {warning}" for warning in warnings)))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=config.PROJECT_ROOT / "COV_ALBUM_SEARCH.md")
    args = parser.parse_args()
    try:
        document = report(config.PROJECT_ROOT, config.ARTWORK_CATALOG_PATH, config.ARTWORK_MANIFEST_PATH)
        atomic_write(args.output, document.encode("utf-8"))
        print(f"Wrote {args.output}")
    except (AssetError, OSError) as error:
        parser.exit(1, f"COV album queue: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
