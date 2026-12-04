"""Command-line data construction, auditing and review integration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import apply_reviews, audit_manifest, review_sheet
from .manifest import assigned_split, manifest_summary, read_manifest, rebase_record, write_manifest
from .native_urbancars import export_native_urbancars
from .urbancars import CUE_TYPES, import_urbancars, prepare_urbancars_components
from .waterbirds import prepare_waterbirds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and audit Inference Dynamics datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    waterbirds = commands.add_parser("waterbirds", help="Create Waterbirds manifests and paired references")
    waterbirds.add_argument("--root", required=True)
    waterbirds.add_argument("--output", required=True)
    waterbirds.add_argument("--segmentations")
    waterbirds.add_argument("--places-root")
    waterbirds.add_argument("--seed", type=int, default=17)
    waterbirds.add_argument("--foreground-margin", type=int, default=1)
    waterbirds.add_argument("--unpaired", action="store_true")
    waterbirds.add_argument("--split-assignments")
    urban = commands.add_parser("urbancars-import", help="Import official UrbanCars images, groups and cue masks")
    urban.add_argument("--root", required=True)
    urban.add_argument("--output", required=True)
    urban.add_argument("--cues", nargs="+", choices=CUE_TYPES, default=list(CUE_TYPES))
    export = commands.add_parser("urbancars-export", help="Retain native components using the official source loaders")
    export.add_argument("--official-repo", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val", "test"])
    export.add_argument("--num-train", type=int, default=4000)
    export.add_argument("--num-val", type=int, default=500)
    export.add_argument("--num-test", type=int, default=500)
    export.add_argument("--image-size", type=int, default=256)
    components = commands.add_parser("urbancars-pairs", help="Remove or resample selected UrbanCars components")
    components.add_argument("--components", required=True)
    components.add_argument("--output", required=True)
    components.add_argument("--seed", type=int, default=17)
    components.add_argument("--cues", nargs="+", choices=CUE_TYPES, default=list(CUE_TYPES))
    components.add_argument("--split-assignments")
    audit = commands.add_parser("audit", help="Check pair geometry, masks, non-target pixels and provenance")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--output", required=True)
    audit.add_argument("--outside-tolerance", type=float, default=0.0)
    review = commands.add_parser("apply-review", help="Integrate attributed pair quality decisions")
    review.add_argument("--manifest", required=True)
    review.add_argument("--reviews", required=True)
    review.add_argument("--output", required=True)
    review.add_argument("--keep-rejected", action="store_true")
    sheet = commands.add_parser("review-sheet", help="Render image, reference and mask contact sheets")
    sheet.add_argument("--manifest", required=True)
    sheet.add_argument("--output-dir", required=True)
    sheet.add_argument("--page-size", type=int, default=48)
    split = commands.add_parser("reweight-split", help="Reserve an independent split from training sources")
    split.add_argument("--manifest", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--fraction", type=float, default=0.1)
    split.add_argument("--seed", type=int, default=17)
    align = commands.add_parser("align-splits", help="Apply an existing source-level split allocation to a paired manifest")
    align.add_argument("--manifest", required=True)
    align.add_argument("--assignments", required=True)
    align.add_argument("--output", required=True)
    return parser


def reserve_reweight_split(manifest: str | Path, output: str | Path, *, fraction: float = 0.1, seed: int = 17) -> Path:
    import random
    from collections import defaultdict

    if not 0 < fraction < 1:
        raise ValueError("fraction must be strictly between zero and one")
    records = read_manifest(manifest)
    if any(record["split"] == "reweight" for record in records):
        raise ValueError("Manifest already contains a reweight split")
    groups: dict[int, set[str]] = defaultdict(set)
    for record in records:
        if record["split"] == "train":
            groups[record["group"]].add(record["source_id"])
    selected = set()
    rng = random.Random(seed)
    for group, sources in sorted(groups.items()):
        ordered = sorted(sources)
        if len(ordered) < 2:
            raise ValueError(f"Group {group} needs at least two sources for a disjoint reweight split")
        count = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
        selected.update(rng.sample(ordered, count))
    revised = []
    for record in records:
        record = rebase_record(record, manifest, output)
        if record["source_id"] in selected:
            record["split"] = "reweight"
        revised.append(record)
    return write_manifest(output, revised)


def align_splits(manifest: str | Path, assignments: str | Path, output: str | Path) -> Path:
    sources = read_manifest(manifest)
    allocation = {record["source_id"]: record["split"] for record in read_manifest(assignments)}
    revised = []
    for record in sources:
        assigned = assigned_split(record["source_id"], record["split"], allocation)
        donor = record.get("metadata", {}).get("donor_source_id")
        if donor is not None:
            if donor not in allocation or allocation[donor] != assigned:
                raise ValueError(
                    f"Donor {donor} would cross the assigned split of {record['source_id']}. "
                    "Rebuild pairs with --split-assignments before reviewing them."
                )
        record = rebase_record(record, manifest, output)
        record["split"] = assigned
        if donor is not None:
            record["metadata"] = {**record["metadata"], "donor_split": assigned}
        revised.append(record)
    return write_manifest(output, revised)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "waterbirds":
        path = prepare_waterbirds(args.root, args.output, segmentations=args.segmentations, places_root=args.places_root, seed=args.seed, foreground_margin=args.foreground_margin, paired=not args.unpaired, split_assignments=args.split_assignments)
    elif args.command == "urbancars-import":
        path = import_urbancars(args.root, args.output, cue_types=tuple(args.cues))
    elif args.command == "urbancars-export":
        path = export_native_urbancars(args.official_repo, args.output, splits=tuple(args.splits), num_train=args.num_train, num_val=args.num_val, num_test=args.num_test, image_size=args.image_size)
        print(json.dumps({"component_manifest": str(path)}))
        return
    elif args.command == "urbancars-pairs":
        path = prepare_urbancars_components(args.components, args.output, seed=args.seed, cue_types=tuple(args.cues), split_assignments=args.split_assignments)
    elif args.command == "audit":
        result = audit_manifest(args.manifest, args.output, args.outside_tolerance)
        print(json.dumps({"report": args.output, "summary": result["summary"], "failed": result["failed"]}))
        if result["failed"]:
            raise SystemExit(2)
        return
    elif args.command == "apply-review":
        path = apply_reviews(args.manifest, args.reviews, args.output, keep_rejected=args.keep_rejected)
    elif args.command == "review-sheet":
        path = review_sheet(args.manifest, args.output_dir, page_size=args.page_size)
        print(json.dumps({"review_sheet": str(path)}))
        return
    elif args.command == "align-splits":
        path = align_splits(args.manifest, args.assignments, args.output)
    else:
        path = reserve_reweight_split(args.manifest, args.output, fraction=args.fraction, seed=args.seed)
    print(json.dumps({"manifest": str(path), **manifest_summary(read_manifest(path))}))


if __name__ == "__main__":
    main()
