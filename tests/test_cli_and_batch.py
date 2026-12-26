"""Tests for CLI parsing, assets discovery, doctor diagnostics, SHA-256 verification, and batch resume."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mhr_mocap.assets import Assets, resolve_checkpoint_dir
from mhr_mocap.batch import discover_videos, run_batch
from mhr_mocap.cli import _parse_time, build_parser
from mhr_mocap.doctor import run_doctor
from mhr_mocap.downloader import SHA256, _verify_or_skip, sha256_file


def test_cli_subcommands_and_time_parsing():
    assert _parse_time(None) is None
    assert _parse_time("12.5") == 12.5
    assert _parse_time("01:30") == 90.0
    assert _parse_time("01:02:03.5") == 3723.5

    p = build_parser()
    a_run = p.parse_args(
        [
            "run", "clip.mp4", "-o", "out", "--mode", "balanced", "-s", "--no-render",
            "--start", "0:05", "--end", "0:12", "--multi-person", "--max-people", "3",
            "--detector", "fasterrcnn_v2", "--no-interperson-collision",
        ]
    )
    assert a_run.command == "run"
    assert a_run.static_cam is True
    assert a_run.no_render is True
    assert a_run.start == 5.0 and a_run.end == 12.0
    assert a_run.multi_person is True and a_run.max_people == 3
    assert a_run.detector == "fasterrcnn_v2" and a_run.no_interperson_collision is True

    a_batch = p.parse_args(["--json-logs", "batch", "videos/", "-o", "batch_out", "--glob", "*.mp4", "--no-resume"])
    assert a_batch.command == "batch"
    assert a_batch.json_logs is True
    assert a_batch.no_resume is True

    a_dl = p.parse_args(["download", "--models", "detector", "sapiens2", "--verify"])
    assert a_dl.command == "download"
    assert a_dl.models == ["detector", "sapiens2"]
    assert a_dl.verify is True

    a_doc = p.parse_args(["doctor", "--json"])
    assert a_doc.command == "doctor" and a_doc.as_json is True

    a_srv = p.parse_args(["serve", "--host", "127.0.0.1", "--port", "9000", "--allow-local-paths", "--allow-private-urls"])
    assert a_srv.command == "serve"
    assert a_srv.port == 9000 and a_srv.allow_local_paths is True and a_srv.allow_private_urls is True

    a_cui = p.parse_args(["comfyui", "outputs/duet", "--width", "512", "--height", "896", "--passes", "scail2_drive", "scail2_mask"])
    assert a_cui.command == "comfyui"
    assert a_cui.width == 512 and a_cui.height == 896
    assert a_cui.passes == ["scail2_drive", "scail2_mask"]


def test_assets_env_resolution_and_missing_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MHR_MOCAP_CHECKPOINT_DIR", raising=False)
    monkeypatch.delenv("MOCAP_CHECKPOINT_DIR", raising=False)
    monkeypatch.delenv("EXMR_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("MHR_MOCAP_CACHE_DIR", str(tmp_path / "cache"))

    assert resolve_checkpoint_dir() == (tmp_path / "cache" / "checkpoints").resolve()

    monkeypatch.setenv("EXMR_CHECKPOINT_DIR", str(tmp_path / "exmr_ckpts"))
    assert resolve_checkpoint_dir() == (tmp_path / "exmr_ckpts").resolve()

    monkeypatch.setenv("MHR_MOCAP_CHECKPOINT_DIR", str(tmp_path / "primary_ckpts"))
    assert resolve_checkpoint_dir() == (tmp_path / "primary_ckpts").resolve()

    assets = Assets(root=tmp_path / "empty", sam3db_repo=tmp_path / "no_repo")
    with pytest.raises(FileNotFoundError, match="mhr-mocap download"):
        assets.check()


def test_doctor_report_schema(tmp_path: Path):
    assets = Assets(root=tmp_path / "ckpts", sam3db_repo=tmp_path / "missing_repo")
    info = run_doctor(assets=assets)
    assert info["ready"] is False
    assert "version" in info and "gpu" in info and "assets" in info
    assert info["packages"]["moge_vendored"] is True
    assert len(info["errors"]) >= 1


def test_downloader_sha256_verification(tmp_path: Path):
    f = tmp_path / "dummy.bin"
    payload = b"mhr-mocap-checksum-test"
    f.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_file(f) == expected

    # Existing file without verify -> skipped (True)
    assert _verify_or_skip(f, "yolo/yolo11m.pt", verify=False) is True
    # Existing file with verify and wrong hash -> False (triggers re-download)
    assert _verify_or_skip(f, "yolo/yolo11m.pt", verify=True) is False
    # Missing file -> False
    assert _verify_or_skip(tmp_path / "absent.pt", "yolo/yolo11m.pt", verify=True) is False
    assert len(SHA256) == 6


def test_batch_discovery_idempotent_resume_and_error_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    in_dir = tmp_path / "videos"
    (in_dir / "sub").mkdir(parents=True)
    v1 = in_dir / "clip_a.mp4"
    v2 = in_dir / "sub" / "clip_b.mov"
    v_bad = in_dir / "bad_clip.mp4"
    v_txt = in_dir / "notes.txt"
    for p in (v1, v2, v_bad, v_txt):
        p.write_bytes(b"placeholder")

    # Directory discovery ignores non-video files
    found = discover_videos(in_dir)
    assert [p.name for p in found] == ["bad_clip.mp4", "clip_a.mp4", "clip_b.mov"]

    # Text manifest discovery skips blank lines and comments
    manifest_txt = tmp_path / "list.txt"
    manifest_txt.write_text(f"# comment\n{v1}\n\n{v2}\n", encoding="utf-8")
    assert discover_videos(manifest_txt) == [v1.resolve(), v2.resolve()]

    # JSON manifest discovery
    manifest_json = tmp_path / "list.json"
    manifest_json.write_text(json.dumps({"videos": [str(v1), str(v_bad)]}), encoding="utf-8")
    assert discover_videos(manifest_json) == [v1.resolve(), v_bad.resolve()]

    # Mock pipeline execution: succeeds for clip_a & clip_b, fails for bad_clip
    calls: list[str] = []

    def fake_run_video(video_path: Path, out_dir: Path, options=None, assets=None, progress_cb=None):
        calls.append(video_path.name)
        if "bad" in video_path.name:
            raise RuntimeError("corrupt video stream")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.npz").write_bytes(b"NPZ")
        (out_dir / f"{video_path.stem}.bvh").write_text("HIERARCHY\n", encoding="utf-8")
        (out_dir / "run.json").write_text(
            json.dumps({"frames": 45, "diagnostics": {"mean_reproj_px": 4.2}}),
            encoding="utf-8",
        )

    monkeypatch.setattr("mhr_mocap.batch.run_video", fake_run_video)

    out_root = tmp_path / "batch_out"
    rep1 = run_batch([v1, v_bad, v2], out_root, resume=True, continue_on_error=True)
    assert rep1["total"] == 3
    assert rep1["succeeded"] == 2
    assert rep1["failed"] == 1
    assert rep1["skipped"] == 0
    assert (out_root / "batch_report.json").is_file()
    assert (out_root / "bad_clip" / "error.json").is_file()
    assert calls == ["clip_a.mp4", "bad_clip.mp4", "clip_b.mov"]

    # Second run with resume=True skips clip_a & clip_b, retries only bad_clip!
    calls.clear()
    rep2 = run_batch([v1, v_bad, v2], out_root, resume=True, continue_on_error=True)
    assert rep2["skipped"] == 2
    assert rep2["succeeded"] == 0
    assert rep2["failed"] == 1
    assert calls == ["bad_clip.mp4"]

    # Fail-fast mode raises immediately on failure
    with pytest.raises(RuntimeError, match="corrupt video stream"):
        run_batch([v_bad], out_root / "ff", resume=False, continue_on_error=False)


def test_batch_resume_multi_person_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify batch idempotent resume recognizes multi-person scene.json + results_multi.npz layout."""
    from mhr_mocap.pipeline import Options

    vid = tmp_path / "duet.mp4"
    vid.write_bytes(b"MP4")
    calls: list[str] = []

    def fake_run_multi(video_path: Path, out_dir: Path, options=None, assets=None, progress_cb=None):
        calls.append(video_path.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scene.json").write_text(json.dumps({"num_people": 2}), encoding="utf-8")
        (out_dir / "results_multi.npz").write_bytes(b"NPZ")
        (out_dir / "run.json").write_text(json.dumps({"frames": 30, "num_people": 2, "diagnostics": {}}), encoding="utf-8")

    monkeypatch.setattr("mhr_mocap.batch.run_video", fake_run_multi)
    out_root = tmp_path / "mp_out"
    opts = Options(multi_person=True)
    r1 = run_batch([vid], out_root, options=opts, resume=True)
    assert r1["succeeded"] == 1 and calls == ["duet.mp4"]
    calls.clear()
    r2 = run_batch([vid], out_root, options=opts, resume=True)
    assert r2["skipped"] == 1 and calls == []
