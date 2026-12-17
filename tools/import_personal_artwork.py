"""Batch-import local images into the offline Personal Artwork Library."""

import argparse
from collections import Counter
import json
from os.path import abspath
from pathlib import Path
import sys

import config
from src.personal_library import (
    PERSONAL_CATEGORIES, PERSONAL_DIRECTORY, PERSONAL_INDEX, PERSONAL_SOURCE, PERSONAL_STATUS,
    artwork_hashes, personal_image_path, read_personal_index,
)
from tools.artwork_manifest import manifest_lock
from tools.asset_catalog import AssetError, read_json
from tools.asset_images import atomic_write, prepare_image, read_limited, sha256


def input_files(paths: list[Path]):
    for supplied in paths:
        path = Path(abspath(supplied))
        if path.resolve() == path and path.is_dir():
            files = sorted(
                candidate for candidate in path.iterdir()
                if candidate.suffix.casefold() in config.SUPPORTED_IMAGE_EXTENSIONS and not candidate.is_dir()
            )
            if files:
                yield from files
                continue
        yield path


def managed_hashes(root: Path) -> dict[str, str]:
    path = root / "assets" / "artwork_manifest.json"
    if not path.exists():
        return {}
    document = read_json(path)
    entries = document.get("entries")
    if not isinstance(entries, list):
        raise AssetError("The managed artwork manifest has no valid record list.")
    return artwork_hashes(entries)


def import_images(root: Path, paths: list[Path], category: str) -> Counter:
    root = root.resolve()
    if category not in PERSONAL_CATEGORIES:
        raise AssetError("Choose a Personal Library category.")
    index = root / PERSONAL_INDEX
    if index.resolve() != index:
        raise AssetError("Personal Library storage path was redirected.")
    counts = Counter()
    managed = managed_hashes(root)
    with manifest_lock(index):
        records = read_personal_index(root)
        known = artwork_hashes(records)
        protected_roots = (root / "assets", root / PERSONAL_DIRECTORY)
        for source in input_files(paths):
            try:
                resolved = source.resolve(strict=True)
                if resolved == source and resolved.is_dir():
                    raise AssetError("This folder has no JPEG, PNG or WebP images at its top level.")
                if resolved != source or not resolved.is_file():
                    raise AssetError("Choose a regular local file without a redirected path.")
                if any(resolved.is_relative_to(folder) for folder in protected_roots):
                    raise AssetError("Choose your own file outside the managed assets and Personal Library storage.")
                if resolved.suffix.casefold() not in config.SUPPORTED_IMAGE_EXTENSIONS:
                    raise AssetError("Choose a JPEG, PNG or WebP file, or a folder containing those images.")
                raw = read_limited(resolved, config.ARTWORK_INPUT_MAX_BYTES)
                if sha256(raw) in managed:
                    raise AssetError("This file matches managed artwork. Use its existing provider or review workflow.")
                prepared = prepare_image(raw)
                metadata = prepared.metadata()
                digest = metadata["sha256"]
                hashes = {digest, metadata["source_sha256"]}
                if hashes.intersection(managed):
                    raise AssetError("This image matches managed artwork. Use its existing provider or review workflow.")
                if hashes.intersection(known):
                    counts["duplicate"] += 1
                    print(f"Skipped duplicate {source.name}")
                    continue
                relative = personal_image_path(digest)
                target = root / relative
                if target.resolve() != target:
                    raise AssetError("Personal Library image destination was redirected.")
                if target.exists():
                    if sha256(read_limited(target, config.ARTWORK_INPUT_MAX_BYTES)) != digest:
                        raise AssetError("An existing Personal Library file differs from this image.")
                else:
                    atomic_write(target, prepared.content)
                identifier = target.stem
                records.append({
                    **metadata, "id": identifier, "title": resolved.stem, "category": category,
                    "source": PERSONAL_SOURCE, "status": PERSONAL_STATUS, "local_path": relative.as_posix(),
                })
                known.update(dict.fromkeys(hashes, identifier))
                counts["imported"] += 1
                print(f"Imported {source.name} ({prepared.width} x {prepared.height})")
                if metadata["quality_warning"]:
                    print(f"  {metadata['quality_warning']}")
            except (AssetError, OSError, RuntimeError) as error:
                counts["failed"] += 1
                print(f"Skipped {source.name}: {error}", file=sys.stderr)
        if counts["imported"]:
            document = {"schema_version": "1.0", "entries": records}
            atomic_write(index, (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=PERSONAL_CATEGORIES, required=True)
    parser.add_argument("paths", nargs="+", type=Path, metavar="FILE_OR_FOLDER")
    args = parser.parse_args(argv)
    try:
        counts = import_images(config.PROJECT_ROOT, args.paths, args.category)
    except (AssetError, OSError, RuntimeError) as error:
        print(f"Personal Library: {error}", file=sys.stderr)
        return 1
    print(f"Personal Library: {counts['imported']} imported, {counts['duplicate']} duplicates, "
          f"{counts['failed']} skipped with errors.")
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
