"""Resumable artwork records and acquisition reports."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
from math import log
import msvcrt
from pathlib import Path
import re
import unicodedata

import config
from tools.asset_catalog import AssetError, CATEGORIES, Entry, read_json, valid_text
from tools.asset_images import PreparedImage, atomic_write, read_limited, sha256

STATUSES = {"pending", "downloaded", "validated", "manual_review", "unavailable", "restricted", "failed"}
DISCOVERY_SOURCES = {
    "cinematic": ("film_backdrop", {"tmdb"}),
    "fine_art": ("fine_art", {"met", "cleveland", "art_institute_of_chicago", "wikimedia_commons"}),
    "space": ("space_image", {"nasa", "wikimedia_commons"}),
    "landscape": ("landscape_photo", {"wikimedia_commons"}),
}


def discovered_entry(source: str, category: str, key: str, title: str, creator: str | None = None,
                     year: int | None = None) -> Entry:
    kind, providers = DISCOVERY_SOURCES.get(category, (None, ()))
    if (source not in providers or not valid_text(key) or len(key) > 180 or not valid_text(title)
            or (creator is not None and not valid_text(creator))
            or (year is not None and (type(year) is not int or not 1 <= year <= 9999))):
        raise AssetError("Invalid discovered artwork identity.")
    digest = sha256(key.encode("utf-8"))[:24]
    return Entry(f"exp_{source}_{category}_{digest}", title, category, kind, source, title, "mixed",
                 category == "cinematic" or source == "nasa", creator, year, external_id=key)


def normalized_album_name(value: str) -> str:
    return "".join(character for character in unicodedata.normalize("NFKD", value.casefold()) if character.isalnum())


def supplemental_album(title: str, creator: str) -> Entry:
    if not valid_text(title) or not valid_text(creator) or not normalized_album_name(title) or not normalized_album_name(creator):
        raise AssetError("An additional album requires a title and artist.")
    identity = "\0".join((normalized_album_name(creator), normalized_album_name(title)))
    return Entry(
        f"manual_album_{sha256(identity.encode('utf-8'))[:24]}", title.strip(), "albums",
        "album_cover", "user_supplied", f"{creator.strip()} {title.strip()}", "square", False, creator.strip(),
    )


class DuplicateArtwork(AssetError):
    def __init__(self, identifier: str):
        self.identifier = identifier
        super().__init__(f"Exact duplicate of stored artwork {identifier}.")


@contextmanager
def manifest_lock(path: Path):
    lock_path = path.parent / ".artwork.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise AssetError("Another artwork command is updating the manifest. Retry when it finishes.") from None
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class Manifest:
    def __init__(self, root: Path, path: Path, catalog: list[Entry]):
        self.root = root.resolve()
        self.path = path
        self.catalog = {entry.id: entry for entry in catalog}
        self.supplemental: dict[str, Entry] = {}
        self.discovered: dict[str, Entry] = {}
        self.skipped = 0
        self.downloaded = 0
        self.transfers = 0
        self.download_attempts = 0
        self.processed = 0
        self.records = {entry.id: self.initial(entry) for entry in catalog}
        self.last_run = {"processed": 0, "skipped": 0, "downloaded": 0}
        if path.exists():
            data = read_json(path)
            if data.get("schema_version") != "1.0" or not isinstance(data.get("entries"), list):
                raise AssetError("Unsupported artwork manifest schema.")
            supplements = data.get("supplemental_albums", [])
            if not isinstance(supplements, list):
                raise AssetError("Invalid supplemental album list.")
            for item in supplements:
                if not isinstance(item, dict):
                    raise AssetError("Invalid supplemental album record.")
                entry = supplemental_album(item.get("title"), item.get("creator"))
                if item.get("id") != entry.id:
                    raise AssetError("Invalid supplemental album identifier.")
                self.add_supplemental(entry)
            discoveries = data.get("supplemental_artwork", [])
            if not isinstance(discoveries, list):
                raise AssetError("Invalid discovered artwork list.")
            for item in discoveries:
                if not isinstance(item, dict) or not all(isinstance(item.get(key), str)
                    for key in ("preferred_source", "category", "external_id", "title")):
                    raise AssetError("Invalid discovered artwork record.")
                entry = discovered_entry(item["preferred_source"], item["category"], item["external_id"],
                                         item["title"], item.get("creator"), item.get("year"))
                if item.get("id") != entry.id:
                    raise AssetError("Invalid discovered artwork identifier.")
                self.add_discovered(entry)
            previous = data.get("last_run", {})
            if isinstance(previous, dict):
                for key in self.last_run:
                    count = previous.get(key)
                    if type(count) is int and count >= 0:
                        self.last_run[key] = count
            seen = set()
            for record in data["entries"]:
                if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                    raise AssetError("Artwork manifest contains an invalid record.")
                identifier = record["id"]
                if identifier not in self.catalog or identifier in seen or record.get("status") not in STATUSES:
                    raise AssetError("Artwork manifest contains an unknown artwork, duplicate ID or invalid status.")
                seen.add(identifier)
                baseline = self.initial(self.catalog[identifier])
                self.records[identifier] = {
                    **baseline, **record, **{key: baseline[key] for key in ("id", "category", "title", "creator")},
                }
        self.refresh()

    @staticmethod
    def initial(entry: Entry) -> dict:
        return {
            "id": entry.id, "title": entry.title, "creator": entry.creator, "category": entry.category,
            "source": entry.preferred_source, "status": "pending", "verified_match": False,
            "local_path": None, "artwork_type": entry.artwork_type,
        }

    def save(self) -> None:
        data = {"schema_version": "1.0", "last_run": self.last_run, "entries": list(self.records.values())}
        if self.supplemental:
            data["supplemental_albums"] = [
                {"id": entry.id, "title": entry.title, "creator": entry.creator}
                for entry in self.supplemental.values()
            ]
        if self.discovered:
            data["supplemental_artwork"] = [asdict(entry) for entry in self.discovered.values()]
        atomic_write(self.path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))

    def add_supplemental(self, entry: Entry) -> None:
        if entry.id in self.catalog or entry != supplemental_album(entry.title, entry.creator):
            raise AssetError("Invalid or duplicate supplemental album.")
        self.supplemental[entry.id] = entry
        self.catalog[entry.id] = entry
        self.records[entry.id] = self.initial(entry)

    def add_discovered(self, entry: Entry) -> None:
        if entry.id in self.catalog:
            raise AssetError("Duplicate discovered artwork identifier.")
        self.discovered[entry.id] = self.catalog[entry.id] = entry
        self.records[entry.id] = self.initial(entry)

    def path_for(self, entry: Entry, status: str) -> Path:
        folder = "artwork" if status == "validated" else "artwork_review"
        return self.root / "assets" / folder / entry.category / f"{entry.id}.png"

    def existing(self, record: dict) -> Path:
        entry = self.catalog[record["id"]]
        status = record.get("target_status") if record["status"] == "downloaded" else record["status"]
        if status not in {"validated", "manual_review"}:
            raise AssetError("Stored artwork has an invalid destination status.")
        path = self.path_for(entry, status)
        if record.get("local_path") != path.relative_to(self.root).as_posix() or path.resolve() != path:
            raise AssetError("Stored artwork path does not match the catalog destination.")
        return path

    def refresh(self) -> None:
        for identifier, record in self.records.items():
            if record["status"] not in {"validated", "downloaded", "manual_review"}:
                continue
            if record["status"] == "manual_review" and not record.get("local_path"):
                continue
            try:
                path = self.existing(record)
                if sha256(read_limited(path, config.ARTWORK_INPUT_MAX_BYTES)) != record.get("sha256"):
                    raise AssetError("Stored artwork bytes changed.")
            except (AssetError, OSError):
                if record.get("promoting_review") and self.restore_review(record):
                    continue
                self.records[identifier] = {
                    **self.initial(self.catalog[identifier]), "status": "failed",
                    "reason": "A recorded image is missing or changed. Check the original file before retrying.",
                }
                continue
            if record["status"] == "downloaded":
                record["status"] = record.pop("target_status")
                record.pop("promoting_review", None)

    def restore_review(self, record: dict) -> bool:
        staged = self.path_for(self.catalog[record["id"]], "manual_review")
        try:
            if staged.resolve() != staged or sha256(read_limited(staged, config.ARTWORK_INPUT_MAX_BYTES)) != record.get("sha256"):
                return False
        except (AssetError, OSError):
            return False
        record.update(
            status="manual_review", verified_match=False,
            local_path=staged.relative_to(self.root).as_posix(),
            reason="Approval was interrupted before the staged file was moved.",
        )
        record.pop("target_status", None)
        record.pop("promoting_review", None)
        return True

    def update(self, entry: Entry, **details) -> None:
        self.records[entry.id] = {**self.initial(entry), **details}
        self.save()

    def store_image(
        self, entry: Entry, prepared: PreparedImage, details: dict, *, downloaded: bool,
        staged_path: Path | None = None,
    ) -> None:
        metadata = prepared.metadata()
        hashes = {metadata["sha256"], metadata["source_sha256"]}
        for other in self.records.values():
            if other["id"] == entry.id or not other.get("local_path"):
                continue
            if hashes.intersection({other.get("sha256"), other.get("source_sha256")}):
                raise DuplicateArtwork(other["id"])
        signature = metadata.get("perceptual_hash")
        if final_matches := [
            other["id"] for other in self.records.values()
            if other["id"] != entry.id and other.get("local_path")
            and signature and re.fullmatch(r"[0-9a-f]{16}", other.get("perceptual_hash") or "")
            and isinstance(other.get("aspect_ratio"), (int, float)) and other["aspect_ratio"] > 0
            and abs(log(metadata["aspect_ratio"] / other["aspect_ratio"])) < 0.04
            and (int(signature, 16) ^ int(other["perceptual_hash"], 16)).bit_count() <= 4
        ]:
            details = {**details, "possible_duplicates": final_matches[:12]}
        final_status = details["status"]
        target = self.path_for(entry, final_status)
        if target.resolve() != target:
            raise AssetError("The artwork destination points outside the expected local path.")
        if target.exists() and sha256(read_limited(target, config.ARTWORK_INPUT_MAX_BYTES)) != metadata["sha256"]:
            raise AssetError("Artwork destination already exists with different data. Preserve it before retrying.")
        record = {
            **details, **metadata, "status": "downloaded", "target_status": final_status,
            "local_path": target.relative_to(self.root).as_posix(),
            "verified_match": final_status == "validated", "downloaded_from_source": downloaded,
        }
        if staged_path is not None:
            record["promoting_review"] = True
        if entry.id not in self.catalog:
            self.add_supplemental(entry)
        self.update(entry, **record)
        if not target.exists():
            if staged_path is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                staged_path.replace(target)
            else:
                atomic_write(target, prepared.content)
        elif staged_path is not None:
            staged_path.unlink()
        record["status"] = record.pop("target_status")
        record.pop("promoting_review", None)
        self.update(entry, **record)

    def render_report(self) -> str:
        records = list(self.records.values())
        statuses = Counter(row["status"] for row in records)
        stored = [row for row in records if row.get("local_path")]
        downloads = [row for row in stored if row.get("downloaded_from_source")]
        eligible = [row for row in stored if row["status"] == "validated"]
        orientations = Counter(row["orientation"] for row in eligible)
        statuses_line = " · ".join(f"{status} {statuses[status]}" for status in sorted(STATUSES))
        lines = [
            "# CADRE / 35 artwork acquisition report", "",
            f"Catalog entries {len(records) - len(self.supplemental) - len(self.discovered)}. Supplemental albums {len(self.supplemental)}. "
            f"Entries processed in the last run {self.last_run['processed']}. "
            f"Existing files skipped in the last run {self.last_run['skipped']}.",
            "",
            f"Verified provider downloads on disk {len(downloads)}. Downloads saved in the last run "
            f"{self.last_run['downloaded']}. Eligible images {len(eligible)}. Exact duplicate entries "
            f"{sum(bool(row.get('duplicate_of')) for row in records)}.",
            "",
            f"Combined stored image size {sum(row['bytes'] for row in stored):,} bytes. "
            f"Eligible orientations — square {orientations['square']}, portrait {orientations['portrait']}, "
            f"landscape {orientations['landscape']}.", "",
            statuses_line, "",
            f"Supplemental provider records {len(self.discovered)}.",
            "",
            "| Category | Requested | Downloaded on disk | Validated | Staged for review |",
            "|---|---:|---:|---:|---:|",
        ]
        for category in CATEGORIES:
            lines.append(
                f"| {category} | {sum(row['category'] == category and row['id'] not in self.supplemental and row['id'] not in self.discovered for row in records)} | "
                f"{sum(row['category'] == category for row in downloads)} | "
                f"{sum(row['category'] == category for row in eligible)} | "
                f"{sum(row['category'] == category and row['status'] == 'manual_review' for row in stored)} |"
            )
        lines.extend(("", "## Catalog results", "", "| ID | Status | Source | Detail | Provider attempts |",
                      "|---|---|---|---|---|"))
        for row in records:
            reason = row.get("reason") or "Acquisition has not run."
            if row.get("duplicate_of"):
                reason += f" Duplicate of {row['duplicate_of']}."
            if row.get("possible_duplicates"):
                reason += f" Possible visual duplicates: {', '.join(row['possible_duplicates'])}."
            if row["status"] == "manual_review" and row.get("source_url"):
                reason += f" [Review source]({row['source_url']})."
            if row.get("quality_warning"):
                reason += f" {row['quality_warning']}"
            if row.get("manual_import"):
                provenance = row["manual_import"]
                reason += f" Source: {provenance['source_reference']}. Credit: {row['attribution']}."
            album = row.get("album_metadata")
            if album:
                for key, label in (("release_group_mbid", "Release group"), ("release_mbid", "Release"), ("image_id", "Archive image ID")):
                    if album.get(key):
                        reason += f" {label} {album[key]}."
                if row.get("source_url") and album.get("cover_url"):
                    reason += f" [Release artwork]({row['source_url']}) · [Archive front]({album['cover_url']})."
            attempts = " / ".join(
                f"{attempt['provider']} ({attempt['stage']}, {attempt['status']}) {attempt['reason']}"
                for attempt in row.get("provider_diagnostics", [])
            )
            cells = [row["id"], row["status"], row["source"], reason, attempts]
            clean = [str(cell).replace("|", "\\|").replace("\r", " ").replace("\n", " ") for cell in cells]
            lines.append("| " + " | ".join(clean) + " |")
        if any(row["source"] == "tmdb" and row.get("source_url") for row in records):
            lines.extend((
                "", "## Credits", "",
                "This product uses the TMDB API but is not endorsed or certified by TMDB.",
                "", "[TMDB credits and branding](https://developer.themoviedb.org/docs/faq#what-are-the-attribution-requirements)",
            ))
        return "\n".join(lines) + "\n"
