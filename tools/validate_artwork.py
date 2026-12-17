"""Validate local artwork or register a specific authorized catalog image."""

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from tools.asset_catalog import AssetError, CATEGORIES, load_catalog, valid_text
from tools.asset_images import PreparedImage, atomic_write, decode_image, orientation, prepare_image, read_limited, sha256
from tools.artwork_manifest import Manifest, manifest_lock
from tools.artwork_sources import public_url
from tools.manual_albums import import_review, write_review


def scan_artwork(root: Path) -> tuple[int, int]:
    valid = invalid = 0
    seen = {}
    for category in CATEGORIES:
        for path in sorted((root / category).glob("*")):
            if path.suffix.lower() not in config.SUPPORTED_IMAGE_EXTENSIONS or not path.is_file():
                continue
            if path.resolve() != path.absolute():
                print(f"{category}/{path.name}: invalid local path.")
                invalid += 1
                continue
            try:
                contents = read_limited(path, config.ARTWORK_INPUT_MAX_BYTES)
                digest = sha256(contents)
                if digest in seen:
                    raise AssetError(f"Exact duplicate of {seen[digest]}.")
                with decode_image(contents) as image:
                    width, height = image.size
                label = f"{category}/{path.name}"
                seen[digest] = label
                warning = (
                    " Short edge is below the preferred resolution."
                    if min(width, height) < config.ARTWORK_PREFERRED_MIN_SHORT_EDGE else ""
                )
                print(f"{label}: {width} x {height}, {orientation(width, height)}.{warning}")
                valid += 1
            except (AssetError, OSError) as error:
                reason = str(error) if isinstance(error, AssetError) else "Could not read file."
                print(f"{category}/{path.name}: {reason}")
                invalid += 1
    return valid, invalid


def register(manifest: Manifest, identifier: str, image_path: Path | None, attribution: str | None,
             source_url: str | None, *, review_evidence: str | None = None,
             write_report: bool = True) -> None:
    entry = manifest.catalog.get(identifier)
    if entry is None:
        raise AssetError("Unknown catalog artwork identifier.")
    previous = manifest.records[identifier]
    if previous["status"] == "validated":
        print(f"{identifier} already has a verified local image.")
        return
    downloaded = False
    staged_path = None
    if image_path is None:
        if previous["status"] != "manual_review" or not previous.get("local_path"):
            raise AssetError("This item has no downloaded candidate to approve.")
        staged_path = manifest.existing(previous)
        content = read_limited(staged_path, config.ARTWORK_INPUT_MAX_BYTES)
        if sha256(content) != previous["sha256"]:
            raise AssetError("The review candidate changed before approval.")
        with decode_image(content) as decoded:
            original = previous.get("original_width"), previous.get("original_height")
            image = PreparedImage(content, previous["source_sha256"], *decoded.size,
                                  original if all(original) else None, previous.get("perceptual_hash"))
        details = {key: previous.get(key) for key in (
            "source", "source_url", "rights_status", "attribution", "license_url", "external_id",
            "image_url", "provenance", "download_dimensions",
        )}
        if previous.get("rights_status") == "permission_unverified":
            details["rights_status"] = "user_attested_permission"
        if previous.get("provider_diagnostics"):
            details["provider_diagnostics"] = previous["provider_diagnostics"]
        if previous.get("album_metadata"):
            details["album_metadata"] = previous["album_metadata"]
        if review_evidence:
            details["review_evidence"] = review_evidence
        if previous.get("possible_duplicates"):
            details["possible_duplicates"] = previous["possible_duplicates"]
        details.update(status="validated", reason="The user verified the staged candidate and its usage rights.")
        downloaded = bool(previous.get("downloaded_from_source"))
    else:
        if image_path.suffix.lower() not in config.SUPPORTED_IMAGE_EXTENSIONS:
            raise AssetError("Register a JPEG, PNG or WebP image.")
        image = prepare_image(read_limited(image_path, config.ARTWORK_INPUT_MAX_BYTES))
        details = {
            "status": "validated", "source": "user_supplied", "rights_status": "user_attested_permission",
            "attribution": attribution, "source_url": public_url(source_url) if source_url else None,
            "reason": "The user supplied an authorized image and verified the exact catalog match.",
        }
    manifest.store_image(entry, image, details, downloaded=downloaded, staged_path=staged_path)
    if write_report:
        atomic_write(config.ARTWORK_REPORT_PATH, manifest.render_report().encode("utf-8"))
    record = manifest.records[identifier]
    if record["status"] != "validated":
        raise AssetError(record["reason"])
    print(f"{identifier} validated at {record['local_path']}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_mutually_exclusive_group()
    operations.add_argument("--register", nargs=2, metavar=("ID", "FILE"))
    operations.add_argument("--approve", metavar="ID", help="Accept a staged source candidate.")
    operations.add_argument("--review-albums", type=Path, metavar="REVIEW_JSON",
                            help="Scan manual_artwork/albums and write a review JSON.")
    operations.add_argument("--import-albums", type=Path, metavar="REVIEW_JSON",
                            help="Import explicitly authorized rows from an album review JSON.")
    parser.add_argument("--confirm-authorized", action="store_true", help="Confirm use rights and exact visual match.")
    parser.add_argument("--attribution", help="Source credit for a user-supplied image.")
    parser.add_argument("--source-url", help="Public source page for a user-supplied image.")
    parser.add_argument("--min-album-side", type=int, default=0, metavar="PIXELS",
                        help="Require this many pixels on both sides of each reviewed album original at import.")
    args = parser.parse_args(argv)
    if args.min_album_side < 0 or (args.min_album_side and not (args.review_albums or args.import_albums)):
        parser.error("--min-album-side must be nonnegative and used with album review or import.")
    try:
        if args.review_albums or args.import_albums:
            catalog = load_catalog(config.ARTWORK_CATALOG_PATH)
            if args.review_albums:
                manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
                write_review(manifest, args.review_albums, min_side=args.min_album_side)
                return 0
            with manifest_lock(config.ARTWORK_MANIFEST_PATH):
                manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
                counts = import_review(manifest, args.import_albums, min_side=args.min_album_side)
                manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
                if counts["imported"] or counts["existing"]:
                    manifest.save()
                    atomic_write(config.ARTWORK_REPORT_PATH, manifest.render_report().encode("utf-8"))
            print(
                f"Imported {counts['imported']}; already present {counts['existing']}; "
                f"awaiting confirmation {counts['unconfirmed']}; duplicates {counts['duplicates']}; "
                f"failed {counts['failed']}."
            )
            return int(bool(counts["failed"] or counts["duplicates"]))
        if args.register or args.approve:
            if not args.confirm_authorized:
                raise AssetError("Confirm the exact visual match and usage rights with --confirm-authorized.")
            if args.register and not valid_text(args.attribution):
                raise AssetError("Supply attribution for the local image.")
            catalog = load_catalog(config.ARTWORK_CATALOG_PATH)
            with manifest_lock(config.ARTWORK_MANIFEST_PATH):
                manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
                identifier, path = (args.register[0], Path(args.register[1])) if args.register else (args.approve, None)
                register(manifest, identifier, path, args.attribution, args.source_url)
            return 0
        valid, invalid = scan_artwork(config.ARTWORK_DIRECTORY)
        print(f"Local artwork scan: {valid} valid, {invalid} invalid or duplicate.")
        return int(bool(invalid))
    except AssetError as error:
        print(f"Artwork validation: {error}", file=sys.stderr)
    except OSError:
        print("Artwork validation could not access the local asset files.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
