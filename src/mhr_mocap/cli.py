"""Production CLI for `mhr-mocap`: run, batch, download, doctor, and serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from mhr_mocap import __version__
from mhr_mocap.assets import Assets


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def _configure_logging(json_logs: bool = False, verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    if json_logs:
        handler.setFormatter(_JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def _parse_time(value: str | None) -> float | None:
    if value is None:
        return None
    parts = value.split(":")
    nums = [float(p) for p in parts]
    return sum(n * (60.0**i) for i, n in enumerate(reversed(nums)))


def _add_pipeline_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=("fast", "balanced", "accurate"), default="accurate")
    p.add_argument("-s", "--static-cam", "--static_cam", dest="static_cam", action="store_true")
    p.add_argument("--snap-to-ground", "--snap_to_ground", dest="snap_to_ground", action="store_true")
    p.add_argument("--start", type=_parse_time, default=None, help="Clip start time (seconds or MM:SS)")
    p.add_argument("--end", type=_parse_time, default=None, help="Clip end time (seconds or MM:SS)")
    p.add_argument("--f-mm", "--f_mm", dest="f_mm", type=float, default=None, help="Known 35mm-eq focal length")
    p.add_argument("--no-auto-fov", "--no_auto_fov", dest="no_auto_fov", action="store_true")
    p.add_argument("--no-scene-calib", "--no_scene_calib", dest="no_scene_calib", action="store_true")
    p.add_argument("--fps30", action="store_true", help="Resample input video to 30 fps")
    p.add_argument("--export-fps", "--export_fps", dest="export_fps", type=float, default=None)
    p.add_argument("--smoothing", choices=("global", "both", "none"), default="global")
    p.add_argument(
        "--detector",
        choices=("fasterrcnn_v2", "fasterrcnn_v2_fast", "fcos", "rtdetrv2_r50", "rtdetrv2_r101", "yolo11m", "yolo11x"),
        default=None,
    )
    p.add_argument(
        "--multi-person",
        "--multi_person",
        dest="multi_person",
        action="store_true",
        help="Reconstruct all detected people in ONE shared world frame with 3D collision avoidance",
    )
    p.add_argument(
        "--max-people",
        "--max_people",
        dest="max_people",
        type=int,
        default=1,
        help="Max people to track (1=single-person default; 0=all detected people; N>=2=top N)",
    )
    p.add_argument(
        "--min-track-frames",
        "--min_track_frames",
        dest="min_track_frames",
        type=int,
        default=10,
        help="Minimum valid frames for secondary tracks in multi-person mode",
    )
    p.add_argument(
        "--min-box-height-frac",
        "--min_box_height_frac",
        dest="min_box_height_frac",
        type=float,
        default=0.12,
        help="Minimum median box height / frame height to filter tiny bystanders",
    )
    p.add_argument(
        "--no-interperson-collision",
        "--no_interperson_collision",
        dest="no_interperson_collision",
        action="store_true",
        help="Disable joint 3D inter-person collision avoidance in multi-person mode",
    )
    p.add_argument("--sapiens2-resolution", "--sapiens2_resolution", dest="sapiens2_resolution", choices=("448x336", "576x432", "1024x768"), default=None)
    p.add_argument("--no-flip-tta", "--no_flip_tta", dest="no_flip_tta", action="store_true")
    p.add_argument("--no-hands", "--no_hands", dest="no_hands", action="store_true")
    p.add_argument("--no-render", "--no_render", dest="no_render", action="store_true")
    p.add_argument("--keep-frames", "--keep_frames", dest="keep_frames", action="store_true")
    p.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", type=Path, default=None)
    p.add_argument("--device", default="cuda")


def _options_from_args(args: argparse.Namespace):
    from mhr_mocap.pipeline import Options

    return Options(
        mode=args.mode,
        detector=args.detector,
        sapiens2_resolution=args.sapiens2_resolution,
        flip_tta=False if args.no_flip_tta else None,
        use_hand_decoder=False if args.no_hands else None,
        static_cam=args.static_cam,
        snap_to_ground=args.snap_to_ground,
        start=args.start,
        end=args.end,
        f_mm=args.f_mm,
        auto_fov=not args.no_auto_fov,
        scene_calib=not args.no_scene_calib,
        fps30=args.fps30,
        export_fps=args.export_fps,
        smoothing=args.smoothing,
        render=not args.no_render,
        keep_frames=args.keep_frames,
        device=args.device,
        multi_person=args.multi_person,
        max_people=args.max_people,
        min_track_frames=args.min_track_frames,
        min_box_height_frac=args.min_box_height_frac,
        interperson_collision=not args.no_interperson_collision,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mhr-mocap",
        description="World-grounded differentiable 3D human body, foot, and hand motion capture on Meta MHR.",
    )
    p.add_argument("--version", action="version", version=f"mhr-mocap {__version__}")
    p.add_argument("--json-logs", action="store_true", help="Emit structured JSON logs to stderr")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = p.add_subparsers(dest="command", required=True)

    # 1. run
    p_run = sub.add_parser("run", help="Reconstruct 3D motion from a single video")
    p_run.add_argument("video", type=Path, help="Input video file")
    p_run.add_argument("-o", "--output-dir", "--output_dir", dest="output_dir", type=Path, default=None)
    _add_pipeline_flags(p_run)

    # 2. batch
    p_batch = sub.add_parser("batch", help="Batch-process a directory or manifest of videos with resume")
    p_batch.add_argument("input", type=Path, help="Video directory, video file, or .json/.txt manifest")
    p_batch.add_argument("-o", "--output-dir", "--output_dir", dest="output_dir", type=Path, required=True)
    p_batch.add_argument("--glob", default="*", help="Filename glob when input is a directory")
    p_batch.add_argument("--no-resume", action="store_true", help="Reprocess clips even if outputs already exist")
    p_batch.add_argument("--fail-fast", action="store_true", help="Abort entire batch on first error")
    p_batch.add_argument("--report", type=Path, default=None, help="Output path for batch_report.json")
    _add_pipeline_flags(p_batch)

    # 3. download
    p_dl = sub.add_parser("download", help="Download and SHA-256 verify required model checkpoints")
    p_dl.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=("all", "detector", "fasterrcnn_v2", "sapiens2", "sam3db", "moge2", "sam3db_repo", "yolo11x", "yolo11m"),
        help="Model components to download (default: all)",
    )
    p_dl.add_argument("--checkpoint-dir", dest="checkpoint_dir", type=Path, default=None)
    p_dl.add_argument("--verify", action="store_true", help="Re-verify SHA-256 hashes of existing files")

    # 4. doctor
    p_doc = sub.add_parser("doctor", help="Check GPU, system binaries, dependencies, and model checkpoints")
    p_doc.add_argument("--checkpoint-dir", dest="checkpoint_dir", type=Path, default=None)
    p_doc.add_argument("--json", dest="as_json", action="store_true", help="Print machine-readable JSON")

    # 5. serve
    p_srv = sub.add_parser("serve", help="Start the FastAPI async GPU job server and webhook worker")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--work-dir", type=Path, default=Path("./jobs"), help="Directory for job DB and artifacts")
    p_srv.add_argument("--checkpoint-dir", dest="checkpoint_dir", type=Path, default=None)
    p_srv.add_argument("--allow-local-paths", action="store_true", help="Allow submitting server-local video paths")
    p_srv.add_argument(
        "--allow-private-urls",
        action="store_true",
        help="Allow video_url and webhook_url targeting private/loopback networks (disabled by default for SSRF protection)",
    )

    # 6. comfyui
    p_cui = sub.add_parser(
        "comfyui",
        help="Export ComfyUI control passes (SCAIL-2 mesh drive & RGB identity masks, depth, normal, OpenPose)",
    )
    p_cui.add_argument("run_dir", type=Path, help="Completed mhr-mocap output directory (single or multi-person)")
    p_cui.add_argument("-o", "--output-dir", dest="output_dir", type=Path, default=None)
    p_cui.add_argument("--width", type=int, default=None, help="Target width (snapped to multiple of 32)")
    p_cui.add_argument("--height", type=int, default=None, help="Target height (snapped to multiple of 32)")
    p_cui.add_argument("--short-side", dest="short_side", type=int, default=512, help="Short side when width/height omitted (default: 512)")
    p_cui.add_argument(
        "--passes",
        nargs="+",
        default=list(("scail2_drive", "scail2_mask", "depth", "normal", "openpose", "person_masks")),
        choices=("scail2_drive", "scail2_mask", "depth", "normal", "openpose", "person_masks"),
    )
    p_cui.add_argument("--sort-by", dest="sort_by", choices=("left_to_right", "area", "prominence"), default="left_to_right")
    p_cui.add_argument("--replacement-mode", dest="replacement_mode", action="store_true", help="White bg mask for SCAIL-2 Replacement Mode")
    p_cui.add_argument("--checkpoint-dir", dest="checkpoint_dir", type=Path, default=None)
    p_cui.add_argument("--device", default="cuda")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(json_logs=args.json_logs, verbose=args.verbose)

    if args.command == "doctor":
        from mhr_mocap.doctor import run_doctor

        assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
        info = run_doctor(assets=assets)
        if args.as_json:
            print(json.dumps(info, indent=2))
        else:
            status = "READY" if info["ready"] else "NOT READY"
            print(f"mhr-mocap {info['version']} doctor: {status}")
            print(f"  Python    : {info['python']} ({info['platform']})")
            gpu = info["gpu"]
            if gpu["devices"]:
                for d in gpu["devices"]:
                    print(f"  GPU [{d['index']}]  : {d['name']} ({d['vram_free_mb']} / {d['vram_total_mb']} MB free)")
            else:
                print(f"  GPU       : none (torch={gpu['torch_version']}, cuda={gpu['cuda_available']})")
            print(f"  Assets    : {info['assets']['checkpoint_dir']}")
            for name, st in info["assets"]["checkpoints"].items():
                mark = "OK" if st["exists"] else "MISSING"
                sz = f" ({st['size_mb']:.1f} MB)" if st["exists"] else ""
                print(f"    - {name:12s}: {mark}{sz}")
            for w in info["warnings"]:
                print(f"  WARNING   : {w}")
            for e in info["errors"]:
                print(f"  ERROR     : {e}")
        return 0 if info["ready"] else 1

    if args.command == "download":
        from mhr_mocap.downloader import ALL_COMPONENTS, download_models

        comps = ALL_COMPONENTS if "all" in args.models else tuple(args.models)
        assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
        res = download_models(components=comps, assets=assets, verify=args.verify)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "run":
        from mhr_mocap.pipeline import run_video

        out_dir = args.output_dir or Path("outputs") / args.video.stem
        opts = _options_from_args(args)
        assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
        run_video(args.video, out_dir, options=opts, assets=assets)
        return 0

    if args.command == "batch":
        from mhr_mocap.batch import discover_videos, run_batch

        vids = discover_videos(args.input, pattern=args.glob)
        opts = _options_from_args(args)
        assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
        report = run_batch(
            vids,
            args.output_dir,
            options=opts,
            assets=assets,
            resume=not args.no_resume,
            continue_on_error=not args.fail_fast,
            report_path=args.report,
        )
        print(json.dumps({k: report[k] for k in ("total", "succeeded", "skipped", "failed", "elapsed_s")}, indent=2))
        return 0 if report["failed"] == 0 else 2

    if args.command == "serve":
        import uvicorn

        from mhr_mocap.server import create_app

        assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
        app = create_app(
            work_dir=args.work_dir,
            assets=assets,
            allow_local_paths=args.allow_local_paths,
            allow_private_urls=args.allow_private_urls,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "comfyui":
        from mhr_mocap.comfyui import export_comfyui_passes

        assets = Assets(root=args.checkpoint_dir) if args.checkpoint_dir else Assets()
        manifest = export_comfyui_passes(
            run_dir=args.run_dir,
            output_dir=args.output_dir,
            assets=assets,
            width=args.width,
            height=args.height,
            short_side=args.short_side,
            passes=tuple(args.passes),
            sort_by=args.sort_by,
            replacement_mode=args.replacement_mode,
            device=args.device,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
