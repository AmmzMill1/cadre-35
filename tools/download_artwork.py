"""Inspect historical provider artwork records without connecting to providers."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from tools.album_artwork import read_permissions
from tools.asset_catalog import AssetError, CATEGORIES, Entry, load_catalog
from tools.asset_http import FetchError, ResponseTooLarge
from tools.asset_images import atomic_write, prepare_image
from tools.artwork_manifest import DuplicateArtwork, Manifest, manifest_lock
from tools.artwork_sources import Candidate, Sources, authorized_sources


def store_candidate(manifest: Manifest, entry: Entry, sources: Sources, candidate: Candidate) -> None:
    assert candidate.image_url is not None
    details = candidate.record()
    downloaded_url = candidate.image_url
    try:
        manifest.download_attempts += 1
        content = sources.http.get(downloaded_url, config.ARTWORK_INPUT_MAX_BYTES)
    except FetchError as error:
        thumbnail = (candidate.album_metadata or {}).get("thumbnail_url")
        if not thumbnail or not (isinstance(error, ResponseTooLarge) or error.status == 404):
            raise
        downloaded_url = thumbnail
        manifest.download_attempts += 1
        content = sources.http.get(downloaded_url, config.ARTWORK_INPUT_MAX_BYTES)
    manifest.transfers += 1
    if candidate.source == "cover_art_archive":
        details["album_metadata"] = {**details["album_metadata"], "downloaded_url": downloaded_url}
    try:
        prepared = prepare_image(content)
    except AssetError as error:
        raise FetchError(str(error)) from None
    if candidate.source == "tmdb":
        landscape = prepared.width > prepared.height
        if prepared.width == prepared.height or landscape != (entry.category == "cinematic"):
            raise AssetError("Decoded TMDB image dimensions disagree with the requested image type.")
    download_dimensions = prepared.original_dimensions
    provider_size = (candidate.provenance or {}).get("provider_dimensions")
    if provider_size:
        width, height = provider_size
        prepared = replace(prepared, original_dimensions=(width, height))
    details["download_dimensions"] = (
        [prepared.width, prepared.height] if download_dimensions is None else list(download_dimensions)
    )
    manifest.store_image(entry, prepared, details, downloaded=True)
    manifest.downloaded += 1


def acquire(
    manifest: Manifest,
    entries: list[Entry],
    sources: Sources,
    approved: dict[str, Candidate],
    *,
    offline: bool = False,
    retry_failed: bool = False,
) -> None:
    for entry in entries:
        previous = manifest.records[entry.id]
        if retry_failed and previous["status"] != "failed":
            continue
        manifest.processed += 1
        if previous.get("local_path") and previous["status"] in {"validated", "manual_review"}:
            manifest.skipped += 1
            continue
        if offline:
            if previous["status"] == "pending":
                manifest.update(entry, **sources.offline(entry).record())
            continue
        if entry.category != "albums" and previous["status"] == "restricted" and previous.get("external_id") and entry.id not in approved:
            continue
        candidate = None
        try:
            if entry.category == "fine_art":
                def save_fine_art(selected: Candidate) -> None:
                    nonlocal candidate
                    candidate = selected
                    store_candidate(manifest, entry, sources, selected)

                candidate = sources.fine_art(entry, save=save_fine_art)
            else:
                candidate = approved.get(entry.id) or sources.resolve(entry)
                if candidate.image_url:
                    store_candidate(manifest, entry, sources, candidate)
            if not candidate.image_url:
                manifest.update(entry, **candidate.record())
        except AssetError as error:
            details = candidate.record() if candidate else {}
            details.update(status="failed", reason=str(error))
            if isinstance(error, DuplicateArtwork):
                details.update(reason="Exact duplicate of stored artwork.", duplicate_of=error.identifier)
            manifest.update(entry, **details)
        print(f"{entry.id} {manifest.records[entry.id]['status']}", flush=True)
    manifest.last_run = {
        "processed": manifest.processed, "skipped": manifest.skipped, "downloaded": manifest.downloaded,
    }
    manifest.save()


def main(argv: list[str] | None = None) -> int:
    from tools.expand_artwork import COLLECTIONS, DETAILED_FIELDS, JOBS, PROVIDERS
    from src.artwork_inventory import load_inventory
    from tools.preview_artwork import show_inventory

    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--all", action="store_true", help="Process all catalog categories (the default).")
    scope.add_argument("--category", choices=CATEGORIES)
    scope.add_argument("--id", action="append", metavar="CATALOG_ID", help="Process a specific catalog ID. Repeatable.")
    scope.add_argument("--expand", action="store_true", help="Run the Phase 09A primary acquisition workflow.")
    parser.add_argument("--provider", choices=PROVIDERS, help="Limit --expand to one provider.")
    parser.add_argument("--repair", action="store_true", help="With --expand, retry only the Phase 09A non-TMDB providers.")
    parser.add_argument("--collection", choices=COLLECTIONS, help="Limit --expand to one collection.")
    parser.add_argument("--limit", type=int, help="Override the stored-file target per provider and collection.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Plan locally without requests or writes.")
    mode.add_argument("--report", action="store_true", help="Show the current local acquisition report.")
    mode.add_argument("--offline", action="store_true", help="Record catalog decisions without requests.")
    mode.add_argument("--discover", action="store_true", help="With --expand, query metadata only, without writes or image downloads.")
    mode.add_argument("--inventory", action="store_true", help="Decode and count Personal Library artwork.")
    mode.add_argument("--coverage", action="store_true", help="Compatibility alias for --inventory.")
    mode.add_argument("--failures", action="store_true", help="Show failed entries and the most recent expansion run.")
    mode.add_argument("--pending-authorization", action="store_true", help="List pending authorizations and staged files.")
    parser.add_argument("--retry-failed", action="store_true", help="Process only prior failed entries.")
    parser.add_argument("--authorized-sources", type=Path, help="JSON of explicitly authorized publisher images.")
    parser.add_argument("--album-permissions", type=Path, help="JSON binding permission to specific archived album fronts.")
    arguments = parser.parse_args(argv)
    if not any((arguments.dry_run, arguments.report, arguments.offline, arguments.inventory,
                arguments.coverage, arguments.failures, arguments.pending_authorization)):
        parser.error("Provider acquisition is archived. Use tools.import_personal_artwork for local images.")
    if any((arguments.provider, arguments.collection, arguments.limit is not None, arguments.discover, arguments.repair)) and not arguments.expand:
        parser.error("Provider, collection, limit and discovery options require --expand.")
    if arguments.expand and any((arguments.offline, arguments.authorized_sources,
                                 arguments.album_permissions, arguments.report)):
        parser.error("Expansion uses provider acquisition and the existing staged approval workflow.")
    if arguments.limit is not None and not 1 <= arguments.limit <= 500:
        parser.error("--limit must be between 1 and 500.")
    try:
        catalog = load_catalog(config.ARTWORK_CATALOG_PATH)
        expansion_log = config.PROJECT_ROOT / "logs" / "artwork_expansion.json"
        repair_log = expansion_log.with_name("artwork_repair.json")
        if arguments.inventory or arguments.coverage:
            show_inventory(load_inventory(config.PROJECT_ROOT), verify=True)
            return 0
        if arguments.failures or arguments.pending_authorization:
            manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
            for row in manifest.records.values():
                queued = row["status"] in {"manual_review", "restricted"} or (
                    row["category"] == "albums" and row["status"] != "validated"
                )
                selected = row["status"] == "failed" if arguments.failures else queued
                if selected:
                    print(json.dumps({key: row.get(key) for key in DETAILED_FIELDS}, ensure_ascii=True))
            if arguments.failures and expansion_log.exists():
                print(expansion_log.read_text(encoding="utf-8"))
            if arguments.failures and repair_log.exists():
                print(repair_log.read_text(encoding="utf-8"))
            if arguments.pending_authorization:
                print("For staged manual album originals and exact-release hashes, see COV_ALBUM_SEARCH.md.")
            return 0
        if arguments.expand:
            if arguments.repair:
                expansion_log = repair_log
            jobs = {(provider, category): arguments.limit or limit
                    for (provider, category), limit in JOBS.items()
                    if arguments.provider in {None, provider} and arguments.collection in {None, category}}
            if arguments.repair:
                priority = (("wikimedia_commons", "landscape"), ("cleveland", "fine_art"), ("met", "fine_art"),
                            ("wikimedia_commons", "fine_art"), ("wikimedia_commons", "space"), ("nasa", "space"),
                            ("art_institute_of_chicago", "fine_art"))
                jobs = {key: jobs[key] for key in priority if key in jobs}
            if not jobs:
                parser.error("The selected provider does not supply that collection.")
            if arguments.dry_run:
                for (provider, category), target in jobs.items():
                    print(f"{provider} {category} target {target}")
                print("No requests or file writes.")
                return 0
        selected = [entry for entry in catalog if arguments.category in {None, entry.category}]
        if arguments.id:
            requested = set(arguments.id)
            selected = [entry for entry in selected if entry.id in requested]
            if len(selected) != len(requested):
                raise AssetError("One or more catalog IDs are unknown. Check artwork_catalog.json.")
        approved = authorized_sources(arguments.authorized_sources, catalog) if arguments.authorized_sources else {}
        album_permissions = read_permissions(arguments.album_permissions, catalog) if arguments.album_permissions else {}
        if arguments.report or arguments.dry_run:
            manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
            if arguments.report:
                print(manifest.render_report(), end="")
            else:
                count = 0
                for entry in selected:
                    record = manifest.records[entry.id]
                    if arguments.retry_failed and record["status"] != "failed":
                        continue
                    if record["local_path"]:
                        decision = "skip existing file"
                    elif entry.id in approved:
                        decision = "retrieve authorized publisher image"
                    elif entry.category == "albums":
                        decision = "verify authorized archive front" if entry.id in album_permissions else (
                            "look up MusicBrainz and archive metadata for review"
                        )
                    elif record["status"] == "restricted" and record.get("external_id"):
                        decision = "keep existing iTunes metadata and restriction"
                    else:
                        candidate = Sources.offline(entry)
                        decision = (
                            f"{candidate.status}: {candidate.reason}"
                            if candidate.status != "pending" else f"query {entry.preferred_source}"
                        )
                    print(f"{entry.id} {decision}")
                    count += 1
                print(f"Dry run evaluated {count} entries. No requests or file writes.")
            return 0
        with manifest_lock(config.ARTWORK_MANIFEST_PATH):
            manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
            acquire(
                manifest, selected, Sources(http=None, album_permissions=album_permissions), approved,
                offline=True, retry_failed=arguments.retry_failed,
            )
            report = manifest.render_report()
            atomic_write(config.ARTWORK_REPORT_PATH, report.encode("utf-8"))
        print(report.split("## Catalog results", 1)[0].rstrip())
        print(f"See {config.ARTWORK_REPORT_PATH.name} for full results.")
        return 0
    except AssetError as error:
        print(f"Artwork acquisition: {error}", file=sys.stderr)
        return 1
    except OSError:
        print("Artwork acquisition could not access the local asset files.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
