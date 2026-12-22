#!/usr/bin/env python3
"""Drop-in ExMR CLI compatibility wrapper (`tools/demo.py`).

Supports legacy `--video <path> --output_dir <dir> -s --no_render --export_fps 30` invocations
directly alongside the modern `mhr-mocap run` CLI.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mhr_mocap.assets import Assets  # noqa: E402
from mhr_mocap.cli import _add_pipeline_flags, _options_from_args  # noqa: E402
from mhr_mocap.pipeline import run_video  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="demo.py", description="ExMR-compatible CLI wrapper for mhr-mocap.")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--output_dir", "--out", dest="output_dir", type=Path, default=None)
    _add_pipeline_flags(p)
    # Accepted for legacy ExMR CLI compatibility
    p.add_argument("--pose_backend", default="sapiens2")
    p.add_argument("--vo", default="masked")
    args = p.parse_args(argv)

    out_dir = args.output_dir or Path("outputs") / args.video.stem
    assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
    run_video(args.video, out_dir, options=_options_from_args(args), assets=assets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
