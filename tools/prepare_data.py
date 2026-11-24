"""Data preparation and deterministic split generation."""

from __future__ import annotations

import argparse
import json
import random
from typing import Sequence


def _image_ids(ann_file: str) -> list[int]:
    with open(ann_file) as f:
        data = json.load(f)
    return [int(im["id"]) for im in data["images"]]


def make_holdout_split(
    ann_file: str,
    num_images: int = 1200,
    seed: int = 0,
    exclude_ids: set[int] | None = None,
) -> list[int]:
    """Deterministic holdout image IDs, excluding the given IDs."""
    ids = sorted(set(_image_ids(ann_file)) - set(exclude_ids or ()))
    rng = random.Random(seed)
    n = min(num_images, len(ids))
    return sorted(rng.sample(ids, n))


def make_whu_val_split(
    ann_file: str, num_val: int = 900, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Deterministic WHU-Mix train/val partition of image IDs."""
    ids = sorted(set(_image_ids(ann_file)))
    rng = random.Random(seed)
    n = min(num_val, len(ids))
    val = sorted(rng.sample(ids, n))
    rest = sorted(set(ids) - set(val))
    return val, rest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic CrowdAI/WHU-Mix split files."
    )
    parser.add_argument(
        "--dataset", required=True, choices=["crowdai", "whu"]
    )
    parser.add_argument("--ann-file", required=True, help="COCO annotation JSON.")
    parser.add_argument("--out", required=True, help="Output split JSON.")
    parser.add_argument("--num-images", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exclude",
        default=None,
        help="JSON with an image_ids list to exclude.",
    )
    parser.add_argument(
        "--exclude-ann",
        default=None,
        help="COCO annotation JSON whose image IDs must be excluded "
        "(for example the official val-small annotation).",
    )
    parser.epilog = (
        "CrowdAI: https://www.aicrowd.com/challenges/mapping-challenge | "
        "WHU-Mix: http://gpcv.whu.edu.cn/data/whu-mix%20(vector)/"
        "whu_mix(vector).html"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dataset == "crowdai":
        exclude: set[int] = set()
        if args.exclude:
            with open(args.exclude) as f:
                exclude = set(json.load(f).get("image_ids", []))
        if args.exclude_ann:
            exclude.update(_image_ids(args.exclude_ann))
        if not exclude:
            raise SystemExit(
                "--exclude or --exclude-ann is required for a CrowdAI "
                "holdout split"
            )
        ids = make_holdout_split(
            args.ann_file, args.num_images, args.seed, exclude
        )
    else:
        ids, _ = make_whu_val_split(args.ann_file, args.num_images, args.seed)

    with open(args.out, "w") as f:
        json.dump({"image_ids": ids}, f)
    print(f"wrote {len(ids)} image ids to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
