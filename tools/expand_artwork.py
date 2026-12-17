"""Phase 09A acquisition orchestration for the existing downloader."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
import json
from pathlib import Path
from typing import Callable

from tools import collection_sources as providers
from tools.artwork_manifest import DuplicateArtwork, Manifest, discovered_entry
from tools.artwork_sources import Candidate, Sources
from tools.asset_catalog import AssetError, Entry
from tools.asset_http import FetchError, https_host
from tools.asset_images import atomic_write

JOBS = {
    ("tmdb", "movies"): 100,
    ("tmdb", "cinematic"): 100,
    ("met", "fine_art"): 80,
    ("cleveland", "fine_art"): 45,
    ("art_institute_of_chicago", "fine_art"): 25,
    ("wikimedia_commons", "fine_art"): 20,
    ("nasa", "space"): 50,
    ("wikimedia_commons", "space"): 50,
    ("wikimedia_commons", "landscape"): 50,
}
PROVIDERS = tuple(dict.fromkeys(provider for provider, _ in JOBS))
COLLECTIONS = tuple(dict.fromkeys(category for _, category in JOBS))
DETAILED_FIELDS = ("id", "title", "source", "status", "reason", "rights_status", "local_path", "source_url")


def tmdb_candidates(sources: Sources, manifest: Manifest, category: str) -> Iterable[tuple[Entry, Candidate]]:
    if not sources.token:
        raise AssetError("Set TMDB_READ_ACCESS_TOKEN in the local .env.")
    films = [entry for entry in manifest.catalog.values() if entry.category == "movies"]
    for film in films:
        previous = manifest.records[film.id]
        if category == "movies":
            if not previous.get("local_path"):
                yield film, sources.tmdb(film)
            continue
        lookup = replace(film, category="cinematic", artwork_type="film_backdrop", creator=film.title,
                         manual_review=True, external_id=film.external_id or previous.get("external_id"))
        known = [
            row for row in manifest.records.values()
            if row["category"] == "cinematic" and row.get("local_path") and row.get("creator") == film.title
            and row.get("source") == "tmdb"
        ]
        if len(known) >= 3:
            continue
        for candidate in sources.tmdb_images(lookup, limit=3):
            if not candidate.image_url:
                if candidate.status == "failed":
                    raise AssetError(candidate.reason)
                print(f"tmdb {film.id}: {candidate.reason}", flush=True)
                continue
            path = candidate.provenance["image_id"]
            entry = discovered_entry("tmdb", "cinematic", f"{candidate.external_id}:{path}",
                                     f"{film.title} — promotional backdrop", film.title, film.year)
            yield entry, candidate


def candidates(sources: Sources, manifest: Manifest, provider: str, category: str, limit: int, diagnostics):
    if provider == "tmdb":
        return tmdb_candidates(sources, manifest, category)
    if provider == "wikimedia_commons":
        return providers.commons(sources.http, category, limit, diagnostics)
    adapters = {"met": providers.met, "cleveland": providers.cleveland, "nasa": providers.nasa,
                "art_institute_of_chicago": providers.chicago}
    return adapters[provider](sources.http, limit, diagnostics)


def run_jobs(
    manifest: Manifest, sources: Sources, jobs: dict[tuple[str, str], int],
    store: Callable[[Manifest, Entry, Sources, Candidate], None], *,
    dry_run: bool = False, retry_failed: bool = False,
) -> list[dict]:
    results = []
    for (provider, category), limit in jobs.items():
        count = Counter()
        diagnostics = providers.ProviderDiagnostics()
        failure = None
        existing = sum(row["source"] == provider and row["category"] == category
                       and bool(row.get("local_path")) for row in manifest.records.values())
        seen = set()
        try:
            if existing < limit or retry_failed:
                for entry, candidate in candidates(sources, manifest, provider, category, limit, diagnostics):
                    if entry.id in seen:
                        continue
                    seen.add(entry.id)
                    previous = manifest.records.get(entry.id, {})
                    if previous.get("local_path") or previous.get("duplicate_of"):
                        count["skipped"] += 1
                        continue
                    if retry_failed and previous.get("status") != "failed":
                        continue
                    manifest.processed += 1
                    count["discovered"] += 1
                    if dry_run:
                        print(f"{provider} {entry.id} {candidate.status} {entry.title}", flush=True)
                        if count["discovered"] >= limit:
                            break
                        continue
                    if entry.id not in manifest.catalog:
                        manifest.add_discovered(entry)
                    transfers = manifest.transfers
                    attempts = manifest.download_attempts
                    try:
                        if candidate.image_url:
                            store(manifest, entry, sources, candidate)
                            count["stored"] += 1
                            count["technical_validated"] += 1
                        else:
                            manifest.update(entry, **candidate.record())
                        count[candidate.status] += 1
                    except DuplicateArtwork as error:
                        manifest.update(entry, **{**candidate.record(), "status": "failed", "reason": str(error),
                                                  "duplicate_of": error.identifier})
                        count["duplicate"] += 1
                    except AssetError as error:
                        manifest.update(entry, **{**candidate.record(), "status": "failed", "reason": str(error)})
                        count["failed"] += 1
                        diagnostics.reject("download", str(error))
                        if provider == "art_institute_of_chicago" and isinstance(error, FetchError) and error.status in {401, 403}:
                            raise AssetError(f"Chicago IIIF image delivery stopped after access denial. {error}") from None
                        disabled = getattr(sources.http, "disabled", None)
                        if (isinstance(error, FetchError) and candidate.image_url and isinstance(disabled, dict)
                                and https_host(candidate.image_url) in disabled):
                            raise AssetError(f"{provider} image delivery paused. {error}") from None
                    finally:
                        count["transferred"] += manifest.transfers - transfers
                        count["download_attempts"] += manifest.download_attempts - attempts
                    print(f"{provider} {entry.id} {manifest.records[entry.id]['status']}", flush=True)
                    if existing + count["stored"] >= limit:
                        break
        except AssetError as error:
            failure = str(error)
            if isinstance(error, providers.ProviderURLRejected):
                diagnostics.reject("url", failure)
        pending = sum(row["source"] == provider and row["category"] == category and row["status"] == "manual_review"
                      for row in manifest.records.values())
        results.append({"provider": provider, "category": category, "target": limit, "already_stored": existing,
                        "pending_review_total": pending,
                        **dict(count), **dict(diagnostics.counts), "reasons": dict(diagnostics.reasons),
                        "provider_failure": failure})
    return results


def format_results(results: list[dict]) -> str:
    lines = ["| Provider | Category | API records | Discovered | Attempts | Transfers | Saved | Technical checks passed | Runtime eligible added | Sent to review | Total in review | Duplicates | Failed | Provider error |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    columns = ("provider", "category", "api_records", "discovered", "download_attempts", "transferred", "stored",
               "technical_validated", "runtime_eligible", "manual_review", "pending_review_total", "duplicate", "failed", "provider_failure")
    for item in results:
        values = [str(item.get(key, 0) or ("—" if key == "provider_failure" else 0)).replace("|", "\\|")
                  for key in columns]
        lines.append("| " + " | ".join(values) + " |")
    for item in results:
        if not item.get("reasons"):
            continue
        lines.extend(("", f"**{item['provider']} / {item['category']}**"))
        for key in ("identity", "url", "rights", "resolution", "api", "download"):
            if count := item.get(f"rejected_{key}"):
                lines.append(f"- {key} rejections {count}")
        lines.extend(f"- {count} × {reason}" for reason, count in item["reasons"].items())
    return "\n".join(lines) + "\n"


def write_run_log(path: Path, results: list[dict]) -> None:
    atomic_write(path, (json.dumps(results, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
