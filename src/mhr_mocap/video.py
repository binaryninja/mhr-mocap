"""Video I/O helpers using ffmpeg/ffprobe and OpenCV (display-rotation and VFR safe)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def probe_video(path: Path | str) -> dict:
    """Return {'fps': float, 'width': int, 'height': int, 'frames': int, 'duration': float, 'vfr': bool}.

    Accounts for display-matrix rotation metadata (90/270 deg portrait videos) so reported width
    and height match ffmpeg's auto-rotated decoded frames.
    """
    path = Path(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:stream_tags=rotate:stream_side_data=rotation",
        "-of",
        "json",
        str(path),
    ]
    info = json.loads(subprocess.check_output(cmd, text=True))
    stream = info["streams"][0]

    def parse_rate(val: str | None) -> float:
        if not val or val == "0/0":
            return 0.0
        num, _, den = val.partition("/")
        return float(num) / float(den or 1.0)

    avg_fps = parse_rate(stream.get("avg_frame_rate"))
    r_fps = parse_rate(stream.get("r_frame_rate"))
    fps = avg_fps or r_fps or 30.0
    vfr = bool(avg_fps > 0.0 and r_fps > 0.0 and abs(r_fps - avg_fps) / max(avg_fps, 1e-6) > 0.05)

    width = int(stream["width"])
    height = int(stream["height"])
    rot = 0
    if isinstance(stream.get("tags"), dict) and "rotate" in stream["tags"]:
        try:
            rot = int(round(float(stream["tags"]["rotate"])))
        except (TypeError, ValueError):
            rot = 0
    for sd in stream.get("side_data_list") or []:
        if isinstance(sd, dict) and "rotation" in sd:
            try:
                rot = int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    if abs(rot) % 180 == 90:
        width, height = height, width

    nb_frames = int(stream["nb_frames"]) if str(stream.get("nb_frames", "")).isdigit() else 0
    duration = float(stream["duration"]) if stream.get("duration") not in (None, "N/A") else (nb_frames / fps if nb_frames else 0.0)
    return {"fps": fps, "width": width, "height": height, "frames": nb_frames, "duration": duration, "vfr": vfr}


def cut_or_resample(
    src: Path | str,
    dst: Path | str,
    start: float | None = None,
    end: float | None = None,
    fps: float | None = None,
) -> Path:
    """Frame-accurate trim and/or constant-fps resample using ffmpeg."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(src)]
    if end is not None:
        dur = end - (start or 0.0)
        if dur <= 0:
            raise ValueError(f"end ({end}) must exceed start ({start})")
        cmd += ["-t", f"{dur:.6f}"]
    cmd += ["-map", "0:v:0", "-an"]
    if fps is not None:
        cmd += ["-vf", f"fps={fps:g}"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)
    return dst


def extract_frames(video_path: Path | str, frame_dir: Path | str) -> tuple[int, int, int, float]:
    """Extract BGR JPEG frames to frame_dir/%06d.jpg via ffmpeg.

    Returns (num_frames, width, height, fps). Reuses existing frames if marker matches.
    """
    video_path = Path(video_path).resolve()
    frame_dir = Path(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    stat = video_path.stat()
    sig = f"{video_path}|{stat.st_size}|{stat.st_mtime_ns}"
    marker = frame_dir / ".extracted.json"
    if marker.is_file():
        prev = json.loads(marker.read_text())
        if prev.get("sig") == sig and (frame_dir / f"{prev['frames'] - 1:06d}.jpg").is_file():
            return prev["frames"], prev["width"], prev["height"], prev["fps"]

    for old in frame_dir.glob("*.jpg"):
        old.unlink()

    meta = probe_video(video_path)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
    ]
    if meta.get("vfr"):
        # Normalize variable-frame-rate phone videos to constant avg_frame_rate so frame indices stay synced
        cmd += ["-vf", f"fps={meta['fps']:.6f}"]
    cmd += [
        "-qscale:v",
        "2",
        "-start_number",
        "0",
        str(frame_dir / "%06d.jpg"),
    ]
    subprocess.run(cmd, check=True)
    paths = sorted(frame_dir.glob("*.jpg"))
    if not paths:
        raise RuntimeError(f"ffmpeg extracted zero frames from {video_path}")
    first = cv2.imread(str(paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read extracted frame {paths[0]}")
    h, w = first.shape[:2]
    info = {"sig": sig, "frames": len(paths), "width": w, "height": h, "fps": float(meta["fps"])}
    marker.write_text(json.dumps(info, indent=2) + "\n")
    return len(paths), w, h, float(meta["fps"])


def frame_paths(frame_dir: Path | str) -> list[Path]:
    return sorted(Path(frame_dir).glob("*.jpg"))


def read_frame_bgr(path: Path | str) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Unable to read frame: {path}")
    return img


def read_frame_rgb(path: Path | str) -> np.ndarray:
    return cv2.cvtColor(read_frame_bgr(path), cv2.COLOR_BGR2RGB)
