"""Tests for the FastAPI async job server, SQLite persistence, security guards, and HMAC webhooks."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from mhr_mocap.assets import Assets
from mhr_mocap.server import JobStore, create_app, sign_webhook_payload


def _wait_terminal(
    client: TestClient,
    job_id: str,
    headers: dict[str, str] | None = None,
    timeout_s: float = 5.0,
    wait_webhook: bool = False,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = client.get(f"/v1/jobs/{job_id}", headers=headers or {})
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            if not wait_webhook or data.get("webhook_status") is not None:
                return data
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout_s}s")


def _make_fake_runner(fail_on_stem: str | None = None, delay_s: float = 0.0):
    def runner(video_path: Path, out_dir: Path, options=None, assets=None, progress_cb=None):
        if progress_cb:
            progress_cb("stage_1", 0.3)
        if delay_s > 0:
            time.sleep(delay_s)
        if fail_on_stem and fail_on_stem in video_path.stem:
            raise ValueError("simulated GPU pipeline failure")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.npz").write_bytes(b"FAKE_NPZ_BYTES")
        (out_dir / f"{video_path.stem}.bvh").write_text("HIERARCHY\nMOTION\n", encoding="utf-8")
        (out_dir / "run.json").write_text(
            json.dumps(
                {
                    "frames": 30,
                    "diagnostics": {"mean_reproj_px": 3.8, "floor_plane_residual_mm": 6.4},
                }
            ),
            encoding="utf-8",
        )
        # Disallowed non-artifact file inside output dir to test extension filtering
        (out_dir / "internal.txt").write_text("should not be served", encoding="utf-8")
        if progress_cb:
            progress_cb("done", 1.0)

    return runner


class _WebhookRecorder:
    """Ephemeral local HTTP server recording received webhook requests."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                recorder.received.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": body,
                        "json": json.loads(body.decode("utf-8")),
                    }
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._srv = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_port}/hook"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def test_upload_lifecycle_artifacts_and_security_guards(tmp_path: Path):
    app = create_app(
        work_dir=tmp_path / "jobs",
        assets=Assets(root=tmp_path / "ckpts", sam3db_repo=tmp_path / "no_repo"),
        runner=_make_fake_runner(),
        api_key="super-secret-key",
        allow_local_paths=False,
        max_upload_bytes=1024,
    )
    auth_x = {"X-API-Key": "super-secret-key"}
    auth_bearer = {"Authorization": "Bearer super-secret-key"}

    with TestClient(app) as client:
        # Public /health endpoint works without auth
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["status"] == "ok"

        # Protected endpoints require valid API key
        assert client.get("/v1/jobs").status_code == 401
        assert client.get("/v1/jobs", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/v1/jobs", headers=auth_bearer).status_code == 200

        # Reject local paths when allow_local_paths=False
        r_loc = client.post("/v1/jobs", json={"video_path": "/etc/passwd"}, headers=auth_x)
        assert r_loc.status_code == 403

        # Reject ambiguous/empty body
        assert client.post("/v1/jobs", json={}, headers=auth_x).status_code == 400

        # Reject disallowed video extension
        r_ext = client.post(
            "/v1/jobs/upload",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
            headers=auth_x,
        )
        assert r_ext.status_code == 400

        # Reject oversized upload (> max_upload_bytes=1024)
        r_big = client.post(
            "/v1/jobs/upload",
            files={"file": ("big.mp4", b"0" * 2048, "video/mp4")},
            headers=auth_x,
        )
        assert r_big.status_code == 413

        # Submit valid multipart upload
        r_up = client.post(
            "/v1/jobs/upload",
            files={"file": ("dance clip!.mp4", b"FAKE_MP4", "video/mp4")},
            data={"options_json": json.dumps({"mode": "fast", "static_cam": True})},
            headers=auth_x,
        )
        assert r_up.status_code == 202
        job_id = r_up.json()["job_id"]

        done = _wait_terminal(client, job_id, headers=auth_bearer)
        assert done["status"] == "completed"
        assert done["progress"] == 1.0
        assert done["diagnostics"]["mean_reproj_px"] == 3.8
        assert "results.npz" in done["artifacts"]
        assert "internal.txt" not in done["artifacts"]

        # Stream valid artifact
        art = client.get(done["artifact_urls"]["results.npz"], headers=auth_x)
        assert art.status_code == 200
        assert art.content == b"FAKE_NPZ_BYTES"

        # Path traversal & disallowed extension checks
        assert client.get(f"/v1/jobs/{job_id}/artifacts/..%2F..%2Fjobs.db", headers=auth_x).status_code in (400, 404)
        assert client.get(f"/v1/jobs/{job_id}/artifacts/.hidden", headers=auth_x).status_code == 400
        assert client.get(f"/v1/jobs/{job_id}/artifacts/internal.txt", headers=auth_x).status_code == 404

        # Cannot cancel a completed job
        assert client.delete(f"/v1/jobs/{job_id}", headers=auth_x).status_code == 409


def test_signed_hmac_webhooks_for_completion_and_failure(tmp_path: Path):
    hook = _WebhookRecorder()
    try:
        secret = "whsec_test_12345"
        app = create_app(
            work_dir=tmp_path / "jobs",
            assets=Assets(root=tmp_path / "ckpts", sam3db_repo=tmp_path / "no_repo"),
            runner=_make_fake_runner(fail_on_stem="broken"),
            allow_local_paths=True,
            allow_private_urls=True,
        )
        ok_vid = tmp_path / "good_clip.mp4"
        bad_vid = tmp_path / "broken_clip.mp4"
        ok_vid.write_bytes(b"MP4")
        bad_vid.write_bytes(b"MP4")

        with TestClient(app) as client:
            r1 = client.post(
                "/v1/jobs",
                json={
                    "video_path": str(ok_vid),
                    "webhook_url": hook.url,
                    "webhook_secret": secret,
                },
            )
            assert r1.status_code == 202
            j1 = _wait_terminal(client, r1.json()["job_id"], wait_webhook=True)
            assert j1["status"] == "completed"
            assert j1["webhook_status"] == "delivered:200"

            r2 = client.post(
                "/v1/jobs",
                json={
                    "video_path": str(bad_vid),
                    "webhook_url": hook.url,
                    "webhook_secret": secret,
                },
            )
            assert r2.status_code == 202
            j2 = _wait_terminal(client, r2.json()["job_id"], wait_webhook=True)
            assert j2["status"] == "failed"
            assert "simulated GPU pipeline failure" in (j2["error"] or "")
            assert j2["webhook_status"] == "delivered:200"

        assert len(hook.received) == 2
        ev1, ev2 = hook.received
        assert ev1["headers"]["x-mhr-mocap-event"] == "job.completed"
        assert ev1["headers"]["x-mhr-mocap-signature"] == sign_webhook_payload(secret, ev1["body"])
        assert ev1["json"]["status"] == "completed"
        assert "results.npz" in ev1["json"]["artifacts"]

        assert ev2["headers"]["x-mhr-mocap-event"] == "job.failed"
        assert ev2["headers"]["x-mhr-mocap-signature"] == sign_webhook_payload(secret, ev2["body"])
        assert ev2["json"]["status"] == "failed"
        assert "simulated GPU pipeline failure" in ev2["json"]["error"]
    finally:
        hook.close()


def test_job_cancellation_and_sqlite_crash_recovery(tmp_path: Path):
    # 1. Queue cancellation while an earlier slow job occupies the single GPU worker
    app = create_app(
        work_dir=tmp_path / "cancel_jobs",
        assets=Assets(root=tmp_path / "ckpts", sam3db_repo=tmp_path / "no_repo"),
        runner=_make_fake_runner(delay_s=0.35),
        allow_local_paths=True,
    )
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"MP4")
    with TestClient(app) as client:
        j1 = client.post("/v1/jobs", json={"video_path": str(vid)}).json()["job_id"]
        j2 = client.post("/v1/jobs", json={"video_path": str(vid)}).json()["job_id"]
        cancel = client.delete(f"/v1/jobs/{j2}")
        assert cancel.status_code == 200
        assert cancel.json()["status"] == "cancelled"
        assert _wait_terminal(client, j1)["status"] == "completed"
        assert client.get(f"/v1/jobs/{j2}").json()["status"] == "cancelled"

    # 2. SQLite crash recovery marks stale `running` jobs failed and returns `queued` jobs
    db_path = tmp_path / "recovery.db"
    store = JobStore(db_path)
    store.create("job_run", vid, tmp_path / "o1", {})
    store.update("job_run", status="running", stage="opt_b")
    store.create("job_q1", vid, tmp_path / "o2", {})
    store.create("job_q2", vid, tmp_path / "o3", {})
    store.close()

    reopened = JobStore(db_path)
    requeued = reopened.recover_on_startup()
    assert requeued == ["job_q1", "job_q2"]
    failed_rec = reopened.get("job_run")
    assert failed_rec is not None and failed_rec["status"] == "failed"
    assert "restart" in (failed_rec["error"] or "").lower()
    reopened.close()


def test_server_multi_person_options_and_nested_artifact_streaming(tmp_path: Path):
    """Verify multi-person options schema, person_XX/ artifact discovery/streaming, and traversal guards."""
    seen_opts: list[dict[str, Any]] = []

    def fake_multi_runner(video_path: Path, out_dir: Path, options=None, assets=None, progress_cb=None):
        seen_opts.append({"multi_person": options.multi_person, "max_people": options.max_people})
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scene.json").write_text(json.dumps({"num_people": 2}), encoding="utf-8")
        (out_dir / "results_multi.npz").write_bytes(b"MULTI_NPZ")
        (out_dir / "run.json").write_text(json.dumps({"frames": 30, "diagnostics": {"num_people": 2}}), encoding="utf-8")
        p0 = out_dir / "person_00"
        p0.mkdir()
        (p0 / "results.npz").write_bytes(b"P0_NPZ")
        (p0 / f"{video_path.stem}_p00.bvh").write_text("HIERARCHY\n", encoding="utf-8")
        # Non-person subfolder should never be exposed
        secret = out_dir / "cache"
        secret.mkdir()
        (secret / "tracks.json").write_text("{}", encoding="utf-8")

    app = create_app(
        work_dir=tmp_path / "mp_jobs",
        assets=Assets(root=tmp_path / "ckpts", sam3db_repo=tmp_path / "no_repo"),
        runner=fake_multi_runner,
        allow_local_paths=True,
    )
    vid = tmp_path / "duet.mp4"
    vid.write_bytes(b"MP4")
    with TestClient(app) as client:
        r = client.post(
            "/v1/jobs",
            json={"video_path": str(vid), "options": {"multi_person": True, "max_people": 3}},
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        done = _wait_terminal(client, job_id)
        assert done["status"] == "completed"
        assert seen_opts == [{"multi_person": True, "max_people": 3}]
        assert "scene.json" in done["artifacts"]
        assert "results_multi.npz" in done["artifacts"]
        assert "person_00/results.npz" in done["artifacts"]
        assert "person_00/duet_p00.bvh" in done["artifacts"]
        assert "cache/tracks.json" not in done["artifacts"]

        # Stream nested person_00 artifact cleanly
        a0 = client.get(done["artifact_urls"]["person_00/results.npz"])
        assert a0.status_code == 200 and a0.content == b"P0_NPZ"
        # Reject non-person subfolder and nested path traversal
        assert client.get(f"/v1/jobs/{job_id}/artifacts/cache/tracks.json").status_code == 400
        assert client.get(f"/v1/jobs/{job_id}/artifacts/person_00/..%2F..%2Fjobs.db").status_code in (400, 404)


def test_ssrf_protection_time_validation_and_atomic_state_transitions(tmp_path: Path):
    """Verify SSRF blocking on private/loopback/IMDS URLs, start<end validation, and atomic claim/cancel."""
    import pytest

    app = create_app(
        work_dir=tmp_path / "ssrf_jobs",
        assets=Assets(root=tmp_path / "ckpts", sam3db_repo=tmp_path / "no_repo"),
        runner=_make_fake_runner(),
        allow_local_paths=True,
        allow_private_urls=False,
    )
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"MP4")

    with TestClient(app) as client:
        # Block loopback & cloud metadata video_url
        assert client.post("/v1/jobs", json={"video_url": "http://127.0.0.1:8080/a.mp4"}).status_code == 400
        assert client.post("/v1/jobs", json={"video_url": "http://169.254.169.254/latest/meta-data/"}).status_code == 400
        assert client.post("/v1/jobs", json={"video_url": "http://10.0.0.5/internal.mp4"}).status_code == 400

        # Block private/loopback webhook_url on both JSON and multipart upload endpoints
        assert (
            client.post("/v1/jobs", json={"video_path": str(vid), "webhook_url": "http://127.0.0.1:9999/hook"}).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/jobs/upload",
                files={"file": ("clip.mp4", b"MP4", "video/mp4")},
                data={"webhook_url": "http://192.168.1.10/hook"},
            ).status_code
            == 400
        )

        # Reject invalid time window end <= start at submission
        assert (
            client.post(
                "/v1/jobs",
                json={"video_path": str(vid), "options": {"start": 10.0, "end": 5.0}},
            ).status_code
            == 422
        )

    # Atomic claim_queued vs cancel_if_queued mutual exclusion & column allowlist
    store = JobStore(tmp_path / "atomic.db")
    store.create("j_claim", vid, tmp_path / "o1", {})
    assert store.claim_queued("j_claim") is True
    assert store.claim_queued("j_claim") is False
    assert store.cancel_if_queued("j_claim") is False

    store.create("j_cancel", vid, tmp_path / "o2", {})
    assert store.cancel_if_queued("j_cancel") is True
    assert store.claim_queued("j_cancel") is False

    with pytest.raises(ValueError, match="Invalid job column"):
        store.update("j_cancel", bad_col="x")
    store.close()

