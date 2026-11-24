"""Evaluation entry point for the Mask2Former building baseline."""

from __future__ import annotations

import argparse
import os
from typing import Sequence


def set_outfile_prefix(cfg, out_dir: str) -> None:
    """Set the COCO metric prediction prefix on every evaluator."""
    prefix = os.path.join(out_dir, "pred")
    evaluators = cfg.test_evaluator
    if isinstance(evaluators, dict):
        evaluators = [evaluators]
    for evaluator in evaluators:
        evaluator.outfile_prefix = prefix


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the Mask2Former-R50 building-mask baseline."
    )
    parser.add_argument("--config", required=True, help="Path to a config file.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    parser.add_argument(
        "--out-dir", default=None, help="Write COCO predictions under this dir."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the model and print a summary; do not touch data.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(args.config, lazy_import=False)
    if args.out_dir:
        set_outfile_prefix(cfg, args.out_dir)

    if args.dry_run:
        from mmdet.registry import MODELS

        model = MODELS.build(cfg.model)
        print(model.__class__.__name__)
        print(f"{sum(p.numel() for p in model.parameters())} parameters")
        return 0

    if not args.checkpoint:
        raise SystemExit("--checkpoint is required unless --dry-run is set")

    runner = Runner.from_cfg(cfg)
    runner.load_checkpoint(args.checkpoint)
    runner.test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
