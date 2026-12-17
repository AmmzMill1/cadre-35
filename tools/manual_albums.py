"""Review and import user-authorized local album covers."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import config
from tools.artwork_manifest import DuplicateArtwork, Manifest, normalized_album_name, supplemental_album
from tools.artwork_sources import https_host, public_url
from tools.asset_catalog import AssetError, Entry, read_json, valid_text
from tools.asset_images import atomic_write, decode_image, prepare_image, read_limited


def filename_index(entries: list[Entry]) -> dict[str, set[str]]:
    index = defaultdict(set)
    for entry in entries:
        if entry.category != "albums":
            continue
        versions = {entry.title}
        if entry.title.casefold().startswith("the "):
            versions.add(entry.title[4:])
        for title in versions:
            aliases = (title, f"{entry.creator or ''} {title}", f"{title} {entry.creator or ''}", entry.id)
            for alias in aliases:
                index[normalized_album_name(alias)].add(entry.id)
    return index


def album_folder(root: Path) -> Path:
    folder = root / "manual_artwork" / "albums"
    if folder.resolve() != folder or not folder.is_dir():
        raise AssetError("Use a local manual_artwork/albums directory inside the project.")
    return folder


def read_original(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file():
        raise AssetError("Expected a local image file inside manual_artwork/albums.")
    return read_limited(path, config.ARTWORK_INPUT_MAX_BYTES)


def scan_albums(manifest: Manifest) -> list[dict]:
    index = filename_index(list(manifest.catalog.values()))
    stored_hashes = {
        digest: record["id"]
        for record in manifest.records.values() if record.get("local_path")
        for digest in (record.get("sha256"), record.get("source_sha256")) if digest
    }
    seen = {}
    result = []
    folder = album_folder(manifest.root)
    for path in sorted(folder.iterdir(), key=lambda file: (file.name.casefold(), file.name)):
        if path.suffix.lower() not in config.SUPPORTED_IMAGE_EXTENSIONS or path.is_dir():
            continue
        matches = sorted(index.get(normalized_album_name(path.stem), ()))
        identifier = matches[0] if len(matches) == 1 else None
        row = {
            "file": path.name, "catalog_id": identifier, "additional_album": None,
            "authorized": False, "source_reference": "", "attribution": "", "source_url": "", "permission_url": "",
            "match_candidates": matches,
            "match": "matched" if identifier else ("ambiguous" if matches else "unmatched"),
        }
        result.append(row)
        try:
            content = read_original(path)
            with decode_image(content) as original:
                row["input_dimensions"] = list(original.size)
            image = prepare_image(content)
        except (AssetError, OSError) as error:
            row.update(
                state="invalid",
                detail=str(error) if isinstance(error, AssetError) else "Could not read the original image.",
            )
            continue
        metadata = image.metadata()
        hashes = (image.source_sha256, metadata["sha256"])
        row.update(
            source_sha256=image.source_sha256, output_dimensions=[image.width, image.height],
            orientation=metadata["orientation"], aspect_ratio=metadata["aspect_ratio"],
            quality_warning=metadata["quality_warning"],
        )
        existing = next((stored_hashes[digest] for digest in hashes if digest in stored_hashes), None)
        if existing:
            record = manifest.records[existing]
            ready = record["status"] == "validated" and (existing == identifier or (
                record.get("manual_import", {}).get("original_file") == path.name
            ))
            row.update(state="imported" if ready else "duplicate", detail=f"Matches stored artwork {existing}.")
        elif duplicate := next((seen[digest] for digest in hashes if digest in seen), None):
            row.update(state="duplicate", detail=f"Matches input file {duplicate}.")
        else:
            row.update(state="review", detail="Confirm the artwork identity, provenance and permission.")
            for digest in hashes:
                seen[digest] = path.name
    return result


def load_review(path: Path) -> dict[str, dict]:
    document = read_json(path)
    if document.get("schema_version") != "1.0" or not isinstance(document.get("entries"), list):
        raise AssetError("Expected a manual album review document.")
    entries = {}
    for row in document["entries"]:
        if not isinstance(row, dict):
            raise AssetError("Invalid manual album review row.")
        name = row.get("file")
        if (
            not valid_text(name) or Path(name).name != name or name in {".", ".."} or ":" in name
            or name.casefold() in entries or type(row.get("authorized")) is not bool
        ):
            raise AssetError("Invalid or repeated filename in the manual album review.")
        entries[name.casefold()] = row
    return entries


def write_review(manifest: Manifest, path: Path, *, min_side: int = 0) -> None:
    if path.resolve().parent != (manifest.root / "manual_artwork").resolve():
        raise AssetError("Save the review JSON directly under manual_artwork.")
    previous = load_review(path) if path.exists() else {}
    entries = scan_albums(manifest)
    for row in entries:
        old = previous.get(row["file"].casefold(), {})
        if row.get("source_sha256") and row["source_sha256"] == old.get("source_sha256"):
            for key in (
                "catalog_id", "additional_album", "authorized", "source_reference", "attribution",
                "source_url", "permission_url", "release_metadata", "origin_asset_url", "attribution_note",
                "discovery_url", "permission_reference",
            ):
                if key in old:
                    row[key] = old[key]
        sizes = row.get("input_dimensions", [])
        output = row.get("output_dimensions", [])
        dimension = f" {'x'.join(map(str, sizes))} -> {'x'.join(map(str, output))}" if output else ""
        if sizes and min(sizes) < min_side:
            row["resolution_warning"] = f"Original is below the requested {min_side} px on at least one side."
            dimension += f" | below {min_side} px minimum"
        target = row["catalog_id"] or row["match"]
        print(f"{row['file']} | {target} | {row['state']}{dimension}")
    atomic_write(path, (json.dumps({"schema_version": "1.0", "entries": entries}, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    counts = Counter(row["match"] for row in entries)
    states = Counter(row["state"] for row in entries)
    print(
        f"Discovered {len(entries)}; matched {counts['matched']}; unmatched {counts['unmatched']}; "
        f"ambiguous {counts['ambiguous']}; invalid {states['invalid']}; duplicates {states['duplicate']}; "
        f"requiring confirmation {sum(row['state'] == 'review' and not row['authorized'] for row in entries)}."
    )


def reviewed_entry(manifest: Manifest, row: dict) -> Entry:
    identifier = row.get("catalog_id")
    extra = row.get("additional_album")
    if identifier and extra is not None:
        raise AssetError("Specify either a catalog ID or an additional album.")
    if identifier:
        entry = manifest.catalog.get(identifier) if isinstance(identifier, str) else None
        if entry is None or entry.category != "albums":
            raise AssetError("The review must name an existing album catalog ID.")
        return entry
    if not isinstance(extra, dict):
        raise AssetError("Choose a catalog ID or confirm an additional album with a title and artist.")
    entry = supplemental_album(extra.get("title"), extra.get("artist"))
    for original in manifest.catalog.values():
        if original.category == "albums" and original.id != entry.id and (
            normalized_album_name(original.title) == normalized_album_name(entry.title)
            and normalized_album_name(original.creator or "") == normalized_album_name(entry.creator)
        ):
            raise AssetError(f"Use the existing catalog ID {original.id} for this album.")
    return manifest.catalog.get(entry.id, entry)


def import_review(manifest: Manifest, review_path: Path, *, min_side: int = 0) -> Counter:
    counts = Counter()
    folder = album_folder(manifest.root)
    rows = load_review(review_path)
    originals = {path.name: path for path in folder.iterdir() if path.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS}
    for row in rows.values():
        name = row["file"]
        if not row["authorized"]:
            counts["unconfirmed"] += 1
            continue
        try:
            path = originals.get(name)
            if path is None:
                raise AssetError("The reviewed original file is no longer in the folder.")
            if not valid_text(row.get("attribution")) or not valid_text(row.get("source_reference")):
                raise AssetError("An approved image requires a source reference and attribution.")
            content = read_original(path)
            with decode_image(content) as original:
                input_dimensions = list(original.size)
            if min(input_dimensions) < min_side:
                raise AssetError(f"Original must be at least {min_side} px on both sides.")
            image = prepare_image(content)
            if image.source_sha256 != row.get("source_sha256"):
                raise AssetError("The original changed since review. Regenerate the review and confirm the current image.")
            entry = reviewed_entry(manifest, row)
            source_url = public_url(row["source_url"]) if row.get("source_url") else None
            permission_url = public_url(row["permission_url"]) if row.get("permission_url") else None
            provenance = {}
            if discovery := row.get("discovery_url"):
                if not isinstance(discovery, str) or https_host(discovery) != "covers.musichoarders.xyz":
                    raise AssetError("Use a Music Hoarders COV discovery link.")
                query = parse_qs(urlsplit(discovery).query)
                if query.get("artist") != [entry.creator] or query.get("album") != [entry.title]:
                    raise AssetError("COV discovery link must match the reviewed catalog artist and title.")
                if not source_url or https_host(source_url) == "covers.musichoarders.xyz":
                    raise AssetError("Supply the underlying provider release page separately from discovery.")
                if not permission_url and not valid_text(row.get("permission_reference")):
                    raise AssetError("Record permission for this exact cover as a URL or evidence reference.")
                provenance["discovery_url"] = discovery
                if row.get("origin_asset_url"):
                    provenance["origin_asset_url"] = public_url(row["origin_asset_url"])
            if valid_text(row.get("permission_reference")):
                provenance["permission_reference"] = row["permission_reference"].strip()
            previous = manifest.records.get(entry.id, {})
            if previous.get("local_path"):
                if previous["status"] == "validated" and (
                    previous.get("source_sha256") == image.source_sha256 or previous.get("sha256") == image.metadata()["sha256"]
                ):
                    counts["existing"] += 1
                    print(f"{name} already imported as {entry.id}.")
                    continue
                raise AssetError(f"{entry.id} already has stored artwork. The existing asset was preserved.")
            manifest.store_image(
                entry, image,
                {
                    "status": "validated", "source": "user_supplied", "rights_status": "user_attested_permission",
                    "attribution": row["attribution"].strip(),
                    "source_url": source_url,
                    "license_url": permission_url,
                    "reason": "The user confirmed the artwork identity and authorized local storage and display.",
                    "manual_import": {
                        "original_file": name, "source_reference": row["source_reference"].strip(),
                        "input_dimensions": input_dimensions,
                        **provenance,
                    },
                },
                downloaded=False,
            )
            counts["imported"] += 1
            print(f"{name} imported as {entry.id}.")
        except (AssetError, OSError) as error:
            counts["duplicates" if isinstance(error, DuplicateArtwork) else "failed"] += 1
            detail = str(error) if isinstance(error, AssetError) else "Could not access the local artwork files."
            print(f"{name} | {detail}")
    return counts
