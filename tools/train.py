"""Training entry point for the Mask2Former building baseline."""

from __future__ import annotations

import argparse
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Mask2Former-R50 building-mask baseline."
    )
    parser.add_argument("--config", required=True, help="Path to a config file.")
    parser.add_argument("--work-dir", default=None, help="Output directory.")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume.")
    parser.add_argument("--amp", action="store_true", help="Use AMP.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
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
    if args.work_dir:
        cfg.work_dir = args.work_dir
    if args.seed is not None:
        cfg.randomness = dict(seed=args.seed, deterministic=False)
    if args.amp:
        cfg.optim_wrapper.type = "AmpOptimWrapper"

    if args.dry_run:
        from mmdet.registry import MODELS

        model = MODELS.build(cfg.model)
        print(model.__class__.__name__)
        print(f"{sum(p.numel() for p in model.parameters())} parameters")
        return 0

    runner = Runner.from_cfg(cfg)
    if args.resume:
        runner.resume(args.resume)
    runner.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
