"""Production batch runner with idempotent resume, error isolation, and structured JSON reports."""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from mhr_mocap.assets import Assets
from mhr_mocap.pipeline import Options, run_video

log = logging.getLogger("mhr_mocap.batch")

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def discover_videos(source: Path | str, pattern: str = "*") -> list[Path]:
    """Discover input videos from a directory, single video file, or text/JSON manifest."""
    p = Path(source).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Batch input not found: {p}")
    if p.is_file():
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = raw["videos"] if isinstance(raw, dict) and "videos" in raw else raw
            return [Path(x).expanduser().resolve() for x in items]
        if p.suffix.lower() in (".txt", ".list"):
            return [
                Path(line.strip()).expanduser().resolve()
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        return [p]
    # Directory discovery
    vids = sorted(
        f for f in p.rglob(pattern) if f.is_file() and f.suffix.lower() in VIDEO_EXTS
    )
    return vids


def _is_clip_complete(out_dir: Path, stem: str, multi_person: bool = False) -> bool:
    if not (out_dir / "run.json").is_file():
        return False
    if multi_person or (out_dir / "scene.json").is_file():
        return (out_dir / "scene.json").is_file() and (out_dir / "results_multi.npz").is_file()
    return (out_dir / "results.npz").is_file() and (out_dir / f"{stem}.bvh").is_file()


def run_batch(
    videos: Iterable[Path | str],
    output_root: Path | str,
    options: Options | None = None,
    assets: Assets | None = None,
    resume: bool = True,
    continue_on_error: bool = True,
    report_path: Path | str | None = None,
) -> dict:
    """Process a batch of videos sequentially on GPU with resume and failure isolation.

    Each clip writes to `<output_root>/<stem>/` (disambiguated with index suffix if stems collide).
    Writes an atomic `batch_report.json` summarizing all succeeded, skipped, and failed clips.
    """
    t0 = time.perf_counter()
    options = options or Options()
    assets = assets or Assets()
    out_root = Path(output_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rep_path = Path(report_path).expanduser().resolve() if report_path else out_root / "batch_report.json"

    vid_list = [Path(v).expanduser().resolve() for v in videos]
    seen_stems: dict[str, int] = {}
    records: list[dict] = []
    n_ok = n_skip = n_fail = 0

    for idx, vid in enumerate(vid_list, start=1):
        stem = vid.stem
        count = seen_stems.get(stem, 0)
        seen_stems[stem] = count + 1
        clip_dir = out_root / (stem if count == 0 else f"{stem}_{count}")

        if resume and _is_clip_complete(clip_dir, stem, multi_person=options.is_multi_person):
            log.info("[%d/%d] Skipping completed clip: %s", idx, len(vid_list), vid.name)
            diag = json.loads((clip_dir / "run.json").read_text(encoding="utf-8")).get("diagnostics", {})
            records.append(
                {
                    "video": str(vid),
                    "output_dir": str(clip_dir),
                    "status": "skipped",
                    "diagnostics": diag,
                }
            )
            n_skip += 1
            continue

        log.info("[%d/%d] Processing %s -> %s", idx, len(vid_list), vid.name, clip_dir)
        ct0 = time.perf_counter()
        try:
            run_video(vid, clip_dir, options=options, assets=assets)
            run_meta = json.loads((clip_dir / "run.json").read_text(encoding="utf-8"))
            records.append(
                {
                    "video": str(vid),
                    "output_dir": str(clip_dir),
                    "status": "succeeded",
                    "frames": run_meta.get("frames"),
                    "elapsed_s": round(time.perf_counter() - ct0, 2),
                    "diagnostics": run_meta.get("diagnostics", {}),
                }
            )
            n_ok += 1
        except Exception as exc:
            n_fail += 1
            err_info = {
                "video": str(vid),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            clip_dir.mkdir(parents=True, exist_ok=True)
            (clip_dir / "error.json").write_text(json.dumps(err_info, indent=2) + "\n", encoding="utf-8")
            records.append(
                {
                    "video": str(vid),
                    "output_dir": str(clip_dir),
                    "status": "failed",
                    "elapsed_s": round(time.perf_counter() - ct0, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            log.error("[%d/%d] Failed on %s: %s", idx, len(vid_list), vid.name, exc)
            if not continue_on_error:
                raise

    report = {
        "output_root": str(out_root),
        "total": len(vid_list),
        "succeeded": n_ok,
        "skipped": n_skip,
        "failed": n_fail,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "options": {k: v for k, v in asdict(options).items() if k != "boxes_override"},
        "clips": records,
    }
    tmp = rep_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, rep_path)
    return report
