"""Export NASA and cinematic review, or apply hash-bound backdrop approvals."""

import argparse
import json
from pathlib import Path
import sys

import config
from tools.artwork_manifest import Manifest, manifest_lock
from tools.asset_catalog import AssetError, load_catalog, read_json, valid_text
from tools.asset_images import atomic_write, read_limited, sha256
from tools.collection_sources import nasa_rights_evidence
from tools.validate_artwork import register


def nasa_review_reason(row: dict) -> str:
    reason = row.get("reason") or "Image-specific review required."
    if not reason.startswith("Verify image-specific rights"):
        return reason
    provenance = row.get("provenance") or {}
    credits = [value for key in ("credit", "secondary_creator") if (value := provenance.get(key))]
    subject = f"{row['title']} {provenance.get('description') or ''}"
    evidence, reason = nasa_rights_evidence(str(row.get("external_id") or ""), provenance.get("center"), credits, subject)
    return f"{evidence}. Matching rendition still needs verification." if evidence else reason


def export_review(manifest: Manifest, report: Path, sheet: Path) -> None:
    previous = read_json(sheet).get("approvals", []) if sheet.exists() else []
    prior = {(row["id"], row["sha256"]): row for row in previous if isinstance(row, dict)
             and isinstance(row.get("id"), str) and isinstance(row.get("sha256"), str)}
    pending = [row for row in manifest.records.values() if row["status"] == "manual_review"]
    backdrops = [row for row in pending if row["source"] == "tmdb" and row["category"] == "cinematic"
                 and row["artwork_type"] == "film_backdrop" and row.get("local_path")]
    nasa = [row for row in pending if row["source"] == "nasa"]
    approvals = []
    lines = [
        "# CADRE / 35 Phase 09A review", "",
        f"Staged promotional backdrops {len(backdrops)}. Pending NASA records {len(nasa)}.", "",
        "Review the full image, remove near-identical compositions from your approval choices, and verify",
        "permitted local use. In the JSON sheet, mark only cleared backdrops approved and record the",
        "permission evidence. The approval command checks the staged file hash before registration.", "",
    ]
    for heading, items in (("TMDB promotional backdrops", backdrops), ("NASA pending review", nasa)):
        lines.extend((f"## {heading}", "",
                      "| Title | Year | Dimensions | Ratio | Source / local path | Credit and rights | Pending requirement |",
                      "|---|---:|---:|---:|---|---|---|"))
        for row in items:
            provenance = row.get("provenance") or {}
            item = manifest.catalog[row["id"]]
            size = ([row["width"], row["height"]] if row.get("width") and row.get("height")
                    else provenance.get("provider_dimensions"))
            reference = row.get("source_url") or "—"
            location = row.get("local_path")
            if location:
                key = (row["id"], row["sha256"])
                decision = prior.get(key, {})
                approvals.append({"id": key[0], "sha256": key[1], "title": row["title"], "local_path": location,
                                  "approved": decision.get("approved") is True,
                                  "permission_evidence": decision.get("permission_evidence") or ""})
                reference += f" · `{location}`"
            reason = nasa_review_reason(row) if heading.startswith("NASA") else row.get("reason", "")
            if row.get("possible_duplicates"):
                reason += f" Possible duplicates: {', '.join(row['possible_duplicates'])}."
            credit = " / ".join(dict.fromkeys(value for value in (
                provenance.get("credit"), provenance.get("secondary_creator"), row.get("attribution"),
                row.get("rights_status"), row.get("license_url"),
            ) if value))
            cells = ((row.get("creator") or row["title"]) if location else row["title"],
                     item.year or provenance.get("release_year") or (provenance.get("creation_date") or "")[:4] or "—",
                     f"{size[0]} × {size[1]}" if size else "Unknown",
                     f"{size[0] / size[1]:.3f}" if size else "Unknown", reference, credit, reason)
            lines.append("| " + " | ".join(str(cell or "—").replace("|", "\\|").replace("\n", " ").replace("\r", " ")
                                          for cell in cells) + " |")
        lines.append("")
    atomic_write(report, ("\n".join(lines) + "\n").encode("utf-8"))
    atomic_write(sheet, (json.dumps({"schema_version": 1, "approvals": approvals}, indent=2,
                                    ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"Exported {len(backdrops)} staged backdrop and {len(nasa)} NASA review records.")


def apply_review(manifest: Manifest, sheet: Path) -> int:
    document = read_json(sheet)
    approvals = document.get("approvals")
    if document.get("schema_version") != 1 or not isinstance(approvals, list):
        raise AssetError("Invalid backdrop approval sheet.")
    planned = {}
    seen = set()
    for item in approvals:
        if not isinstance(item, dict) or type(item.get("approved")) is not bool or not isinstance(item.get("id"), str):
            raise AssetError("Invalid backdrop approval row.")
        if not item["approved"]:
            continue
        identifier = item["id"]
        evidence = item.get("permission_evidence")
        if identifier in seen or not valid_text(evidence):
            raise AssetError("Each approved backdrop needs one decision with permission evidence.")
        seen.add(identifier)
        row = manifest.records.get(identifier, {})
        if (row.get("source") != "tmdb" or row.get("artwork_type") != "film_backdrop"
                or row.get("rights_status") != "tmdb_noncommercial_terms"
                or not row.get("local_path") or item.get("sha256") != row.get("sha256")):
            raise AssetError(f"Review is stale or the item is not an eligible staged backdrop: {identifier}.")
        if row["status"] == "validated":
            continue
        if row["status"] != "manual_review":
            raise AssetError(f"Backdrop is no longer available for staged review: {identifier}.")
        digest = sha256(read_limited(manifest.existing(row), config.ARTWORK_INPUT_MAX_BYTES))
        if digest != item["sha256"]:
            raise AssetError(f"Staged file changed since review: {identifier}.")
        planned[identifier] = evidence.strip()
    for identifier, evidence in planned.items():
        register(manifest, identifier, None, None, None, review_evidence=evidence, write_report=False)
    if planned:
        atomic_write(config.ARTWORK_REPORT_PATH, manifest.render_report().encode("utf-8"))
    return len(planned)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", action="store_true")
    modes.add_argument("--apply", action="store_true")
    parser.add_argument("--confirm-authorized", action="store_true")
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = args.report or config.PROJECT_ROOT / "logs" / "artwork_review.md"
    sheet = args.sheet or config.PROJECT_ROOT / "logs" / "backdrop_approvals.json"
    try:
        catalog = load_catalog(config.ARTWORK_CATALOG_PATH)
        if args.export:
            export_review(Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog), report, sheet)
        else:
            if not args.confirm_authorized:
                raise AssetError("Confirm the reviewed visual matches and usage evidence with --confirm-authorized.")
            with manifest_lock(config.ARTWORK_MANIFEST_PATH):
                manifest = Manifest(config.PROJECT_ROOT, config.ARTWORK_MANIFEST_PATH, catalog)
                print(f"Registered {apply_review(manifest, sheet)} newly cleared backdrops.")
        return 0
    except (AssetError, OSError) as error:
        print(f"Artwork review: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
