"""Production FastAPI async job server, persistent SQLite queue, and signed webhook worker."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import queue
import shutil
import socket
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from mhr_mocap import __version__
from mhr_mocap.assets import Assets
from mhr_mocap.doctor import run_doctor
from mhr_mocap.pipeline import Options, run_video

log = logging.getLogger("mhr_mocap.server")

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
ALLOWED_ARTIFACT_EXTS = {".npz", ".pt", ".bvh", ".json", ".mp4", ".fbx"}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sign_webhook_payload(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _check_url_target(url: str, label: str, allow_private_urls: bool = False) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{label} must be a valid http(s) URL")
    if allow_private_urls:
        return
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        ipaddress.ip_address(host)
        addrs = [host]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"{label} host could not be resolved: {host}") from exc
        addrs = [info[4][0] for info in infos]
    if not addrs or any(_is_forbidden_ip(a) for a in addrs):
        raise ValueError(
            f"{label} resolves to a private, loopback, or link-local address (blocked for SSRF protection; "
            "pass allow_private_urls=True / --allow-private-urls for trusted internal networks)"
        )


def _build_safe_opener(label: str, allow_private_urls: bool = False) -> urllib.request.OpenerDirector:
    class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            _check_url_target(newurl, label, allow_private_urls=allow_private_urls)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    return urllib.request.build_opener(_SafeRedirectHandler())


def deliver_webhook(
    url: str,
    payload: dict[str, Any],
    secret: str | None = None,
    retries: int = 3,
    timeout_s: float = 10.0,
    allow_private_urls: bool = False,
) -> str:
    """POST a JSON webhook payload with optional HMAC-SHA256 signature and exponential backoff."""
    try:
        _check_url_target(url, "webhook_url", allow_private_urls=allow_private_urls)
    except ValueError as exc:
        log.warning("Blocked webhook URL %s: %s", url, exc)
        return f"blocked:{exc}"

    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"mhr-mocap/{__version__}",
        "X-MHR-Mocap-Event": str(payload.get("event", "job.updated")),
        "X-MHR-Mocap-Job-Id": str(payload.get("job_id", "")),
    }
    if secret:
        headers["X-MHR-Mocap-Signature"] = sign_webhook_payload(secret, body)

    opener = _build_safe_opener("webhook_url", allow_private_urls=allow_private_urls)
    last_err = ""
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                code = int(getattr(resp, "status", 200))
                if 200 <= code < 300:
                    return f"delivered:{code}"
                last_err = f"http_{code}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < retries:
            time.sleep(0.5 * (2**attempt))
    log.warning("Webhook delivery to %s failed after %d attempts: %s", url, retries, last_err)
    return f"failed:{last_err}"


class JobOptionsSchema(BaseModel):
    mode: Literal["fast", "balanced", "accurate"] = "accurate"
    static_cam: bool = False
    snap_to_ground: bool = False
    start: float | None = Field(default=None, ge=0.0)
    end: float | None = Field(default=None, gt=0.0)
    f_mm: float | None = Field(default=None, gt=5.0, lt=500.0)
    auto_fov: bool = True
    scene_calib: bool = True
    fps30: bool = False
    export_fps: float | None = Field(default=None, gt=1.0, le=240.0)
    smoothing: Literal["global", "both", "none"] = "global"
    detector: Literal[
        "fasterrcnn_v2", "fasterrcnn_v2_fast", "fcos", "rtdetrv2_r50", "rtdetrv2_r101", "yolo11m", "yolo11x"
    ] | None = None
    sapiens2_resolution: Literal["448x336", "576x432", "1024x768"] | None = None
    flip_tta: bool | None = None
    use_hand_decoder: bool | None = None
    render: bool = False
    keep_frames: bool = False
    multi_person: bool = False
    max_people: int = Field(default=1, ge=0, le=32)
    min_track_frames: int = Field(default=10, ge=1)
    min_box_height_frac: float = Field(default=0.12, ge=0.0, le=1.0)
    interperson_collision: bool = True

    @model_validator(mode="after")
    def _check_time_range(self) -> JobOptionsSchema:
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError(f"end ({self.end}) must exceed start ({self.start})")
        return self

    def to_options(self, device: str = "cuda") -> Options:
        return Options(
            mode=self.mode,
            detector=self.detector,
            sapiens2_resolution=self.sapiens2_resolution,
            flip_tta=self.flip_tta,
            use_hand_decoder=self.use_hand_decoder,
            static_cam=self.static_cam,
            snap_to_ground=self.snap_to_ground,
            start=self.start,
            end=self.end,
            f_mm=self.f_mm,
            auto_fov=self.auto_fov,
            scene_calib=self.scene_calib,
            fps30=self.fps30,
            export_fps=self.export_fps,
            smoothing=self.smoothing,
            render=self.render,
            keep_frames=self.keep_frames,
            device=device,
            multi_person=self.multi_person,
            max_people=self.max_people,
            min_track_frames=self.min_track_frames,
            min_box_height_frac=self.min_box_height_frac,
            interperson_collision=self.interperson_collision,
        )


class JobCreateRequest(BaseModel):
    video_path: str | None = Field(default=None, description="Server-local path (requires allow_local_paths)")
    video_url: str | None = Field(default=None, description="HTTP(S) URL of input video to fetch")
    options: JobOptionsSchema = Field(default_factory=JobOptionsSchema)
    webhook_url: str | None = Field(default=None, description="Optional HTTP(S) callback URL on completion/failure")
    webhook_secret: str | None = Field(default=None, description="Optional HMAC-SHA256 signing secret")


class JobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    stage: str
    progress: float
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    options: dict[str, Any]
    diagnostics: dict[str, Any] | None = None
    artifacts: list[str] = Field(default_factory=list)
    artifact_urls: dict[str, str] = Field(default_factory=dict)
    webhook_status: str | None = None
    error: str | None = None


class JobStore:
    """Thread-safe SQLite store persisting job state across restarts."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress REAL NOT NULL,
                    video_path TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    webhook_url TEXT,
                    webhook_secret TEXT,
                    webhook_status TEXT,
                    diagnostics_json TEXT,
                    artifacts_json TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create(
        self,
        job_id: str,
        video_path: Path,
        output_dir: Path,
        options: dict[str, Any],
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, stage, progress, video_path, output_dir, options_json,
                    webhook_url, webhook_secret, webhook_status, diagnostics_json, artifacts_json,
                    error, created_at, started_at, finished_at
                ) VALUES (?, 'queued', 'queued', 0.0, ?, ?, ?, ?, ?, NULL, NULL, '[]', NULL, ?, NULL, NULL)
                """,
                (
                    job_id,
                    str(video_path),
                    str(output_dir),
                    json.dumps(options),
                    webhook_url,
                    webhook_secret,
                    now,
                ),
            )
            self._conn.commit()
        return self.get(job_id)  # type: ignore[return-value]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (status, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [dict(r) for r in rows]

    _UPDATABLE_COLS = frozenset(
        {
            "status",
            "stage",
            "progress",
            "webhook_status",
            "diagnostics_json",
            "artifacts_json",
            "error",
            "started_at",
            "finished_at",
        }
    )

    def update(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        invalid = set(fields) - self._UPDATABLE_COLS
        if invalid:
            raise ValueError(f"Invalid job column(s): {sorted(invalid)}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [job_id]
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", vals)
            self._conn.commit()

    def claim_queued(self, job_id: str) -> bool:
        """Atomically transition a `queued` job to `running`; returns False if already cancelled/started."""
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='running', stage='starting', progress=0.01, started_at=? "
                "WHERE job_id=? AND status='queued'",
                (now, job_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def cancel_if_queued(self, job_id: str) -> bool:
        """Atomically transition a `queued` job to `cancelled`; returns False if already running/finished."""
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET status='cancelled', stage='cancelled', finished_at=? "
                "WHERE job_id=? AND status='queued'",
                (now, job_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def recover_on_startup(self) -> list[str]:
        """Mark interrupted `running` jobs failed and return IDs of remaining `queued` jobs."""
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status='failed', stage='failed', error='Interrupted by server restart', finished_at=? WHERE status='running'",
                (now,),
            )
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status='queued' ORDER BY created_at ASC"
            ).fetchall()
            self._conn.commit()
        return [str(r["job_id"]) for r in rows]


class JobWorker:
    """Single-GPU serialized background worker processing queued mocap jobs."""

    def __init__(
        self,
        store: JobStore,
        assets: Assets,
        runner: Callable[..., Any] = run_video,
        device: str = "cuda",
        webhook_fn: Callable[..., str] | None = None,
        allow_private_urls: bool = False,
    ):
        self.store = store
        self.assets = assets
        self.runner = runner
        self.device = device
        self.allow_private_urls = allow_private_urls
        if webhook_fn is not None:
            self.webhook_fn = webhook_fn
        else:
            self.webhook_fn = lambda url, payload, secret=None: deliver_webhook(
                url, payload, secret=secret, allow_private_urls=allow_private_urls
            )
        self._q: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.active_job_id: str | None = None

    @property
    def queue_depth(self) -> int:
        return self._q.qsize()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        for jid in self.store.recover_on_startup():
            self._q.put(jid)
        self._thread = threading.Thread(target=self._loop, name="mhr-mocap-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def enqueue(self, job_id: str) -> None:
        self._q.put(job_id)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                break
            try:
                self._run_one(job_id)
            except Exception:
                log.exception("Unhandled error in worker loop for job %s", job_id)
            finally:
                self.active_job_id = None
                self._q.task_done()

    def _run_one(self, job_id: str) -> None:
        if not self.store.claim_queued(job_id):
            return
        rec = self.store.get(job_id)
        if rec is None:
            return

        self.active_job_id = job_id

        opts_dict = json.loads(rec["options_json"])
        opts = JobOptionsSchema(**opts_dict).to_options(device=self.device)
        out_dir = Path(rec["output_dir"])
        vid_path = Path(rec["video_path"])

        def on_progress(stage: str, pct: float) -> None:
            self.store.update(job_id, stage=stage, progress=round(float(pct), 3))

        event = "job.completed"
        diagnostics: dict[str, Any] | None = None
        artifacts: list[str] = []
        err_msg: str | None = None

        try:
            self.runner(vid_path, out_dir, options=opts, assets=self.assets, progress_cb=on_progress)
            run_json_p = out_dir / "run.json"
            if run_json_p.is_file():
                diagnostics = json.loads(run_json_p.read_text(encoding="utf-8")).get("diagnostics", {})
            if out_dir.is_dir():
                found_arts: list[str] = []
                for f in out_dir.iterdir():
                    if f.is_file() and f.suffix.lower() in ALLOWED_ARTIFACT_EXTS and not f.name.startswith("."):
                        found_arts.append(f.name)
                    elif f.is_dir() and f.name.startswith("person_") and not f.name.startswith("."):
                        for sub in f.iterdir():
                            if sub.is_file() and sub.suffix.lower() in ALLOWED_ARTIFACT_EXTS and not sub.name.startswith("."):
                                found_arts.append(f"{f.name}/{sub.name}")
                artifacts = sorted(found_arts)
            self.store.update(
                job_id,
                status="completed",
                stage="completed",
                progress=1.0,
                diagnostics_json=json.dumps(diagnostics) if diagnostics is not None else None,
                artifacts_json=json.dumps(artifacts),
                finished_at=_utc_now(),
            )
        except Exception as exc:
            event = "job.failed"
            err_msg = f"{type(exc).__name__}: {exc}"
            log.error("Job %s failed: %s", job_id, err_msg)
            self.store.update(
                job_id,
                status="failed",
                stage="failed",
                error=err_msg,
                finished_at=_utc_now(),
            )

        wh_url = rec.get("webhook_url")
        if wh_url:
            final_rec = self.store.get(job_id) or {}
            wh_payload = {
                "event": event,
                "job_id": job_id,
                "status": final_rec.get("status"),
                "finished_at": final_rec.get("finished_at"),
                "diagnostics": diagnostics,
                "artifacts": artifacts,
                "error": err_msg,
            }
            wh_status = self.webhook_fn(wh_url, wh_payload, secret=rec.get("webhook_secret"))
            self.store.update(job_id, webhook_status=wh_status)


def _format_job(rec: dict[str, Any]) -> JobResponse:
    artifacts = json.loads(rec["artifacts_json"])
    jid = rec["job_id"]
    return JobResponse(
        job_id=jid,
        status=rec["status"],
        stage=rec["stage"],
        progress=float(rec["progress"]),
        created_at=rec["created_at"],
        started_at=rec["started_at"],
        finished_at=rec["finished_at"],
        options=json.loads(rec["options_json"]),
        diagnostics=json.loads(rec["diagnostics_json"]) if rec["diagnostics_json"] else None,
        artifacts=artifacts,
        artifact_urls={name: f"/v1/jobs/{jid}/artifacts/{name}" for name in artifacts},
        webhook_status=rec["webhook_status"],
        error=rec["error"],
    )


def _validate_http_url(url: str, label: str, allow_private_urls: bool = False) -> None:
    try:
        _check_url_target(url, label, allow_private_urls=allow_private_urls)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _download_input_video(
    url: str,
    dst_dir: Path,
    max_bytes: int = 512 * 1024 * 1024,
    allow_private_urls: bool = False,
) -> Path:
    _validate_http_url(url, "video_url", allow_private_urls=allow_private_urls)
    parsed = urllib.parse.urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTS:
        suffix = ".mp4"
    dst = dst_dir / f"input{suffix}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": f"mhr-mocap/{__version__}"})
    opener = _build_safe_opener("video_url", allow_private_urls=allow_private_urls)
    written = 0
    try:
        with opener.open(req, timeout=60) as resp, dst.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    out.close()
                    dst.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"Video exceeds max size ({max_bytes // (1024*1024)} MB)")
                out.write(chunk)
    except ValueError as exc:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return dst


def create_app(
    work_dir: Path | str = "./jobs",
    assets: Assets | None = None,
    runner: Callable[..., Any] = run_video,
    webhook_fn: Callable[..., str] | None = None,
    device: str = "cuda",
    allow_local_paths: bool = False,
    allow_private_urls: bool = False,
    api_key: str | None = None,
    max_upload_bytes: int = 512 * 1024 * 1024,
) -> FastAPI:
    """Create the production FastAPI application."""
    work_root = Path(work_dir).expanduser().resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    resolved_assets = assets or Assets()
    expected_key = api_key if api_key is not None else os.environ.get("MHR_MOCAP_API_KEY", "").strip() or None

    store = JobStore(work_root / "jobs.db")
    worker = JobWorker(
        store=store,
        assets=resolved_assets,
        runner=runner,
        device=device,
        webhook_fn=webhook_fn,
        allow_private_urls=allow_private_urls,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        worker.start()
        try:
            yield
        finally:
            worker.stop()
            store.close()

    app = FastAPI(
        title="mhr-mocap Production API",
        version=__version__,
        description="Async GPU motion-capture job queue, artifact streaming, and signed webhooks.",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.worker = worker

    def verify_auth(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        if expected_key is None:
            return
        token = x_api_key
        if not token and authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        if not token or not hmac.compare_digest(token, expected_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "queue_depth": worker.queue_depth,
            "active_job_id": worker.active_job_id,
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        info = run_doctor(assets=resolved_assets)
        if not info["ready"]:
            raise HTTPException(status_code=503, detail=info)
        return info

    @app.post("/v1/jobs", response_model=JobResponse, status_code=202, dependencies=[Depends(verify_auth)])
    def submit_job(req: JobCreateRequest) -> JobResponse:
        if bool(req.video_path) == bool(req.video_url):
            raise HTTPException(status_code=400, detail="Provide exactly one of `video_path` or `video_url`")
        if req.webhook_url:
            _validate_http_url(req.webhook_url, "webhook_url", allow_private_urls=allow_private_urls)

        job_id = uuid.uuid4().hex[:16]
        job_dir = work_root / job_id
        out_dir = job_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        if req.video_path:
            if not allow_local_paths:
                raise HTTPException(
                    status_code=403,
                    detail="Local path submission is disabled; use POST /v1/jobs/upload or start with --allow-local-paths",
                )
            vid_p = Path(req.video_path).expanduser().resolve()
            if not vid_p.is_file():
                raise HTTPException(status_code=404, detail=f"Video file not found: {vid_p}")
        else:
            assert req.video_url is not None
            vid_p = _download_input_video(
                req.video_url, job_dir / "input", max_bytes=max_upload_bytes, allow_private_urls=allow_private_urls
            )

        rec = store.create(
            job_id=job_id,
            video_path=vid_p,
            output_dir=out_dir,
            options=req.options.model_dump(),
            webhook_url=req.webhook_url,
            webhook_secret=req.webhook_secret,
        )
        worker.enqueue(job_id)
        return _format_job(rec)

    @app.post("/v1/jobs/upload", response_model=JobResponse, status_code=202, dependencies=[Depends(verify_auth)])
    async def upload_job(
        file: UploadFile = File(...),
        options_json: str = Form(default="{}"),
        webhook_url: str | None = Form(default=None),
        webhook_secret: str | None = Form(default=None),
    ) -> JobResponse:
        try:
            opts = JobOptionsSchema(**json.loads(options_json))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid options_json: {exc}") from exc
        if webhook_url:
            _validate_http_url(webhook_url, "webhook_url", allow_private_urls=allow_private_urls)

        orig_name = Path(file.filename or "upload.mp4").name
        suffix = Path(orig_name).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension {suffix!r}; allowed: {sorted(ALLOWED_VIDEO_EXTS)}")

        job_id = uuid.uuid4().hex[:16]
        job_dir = work_root / job_id
        in_dir = job_dir / "input"
        out_dir = job_dir / "output"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in Path(orig_name).stem) or "clip"
        vid_p = in_dir / f"{safe_stem}{suffix}"

        written = 0
        with vid_p.open("wb") as dst:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_upload_bytes:
                    dst.close()
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise HTTPException(status_code=413, detail="Uploaded video exceeds max allowed size")
                dst.write(chunk)
        await file.close()

        rec = store.create(
            job_id=job_id,
            video_path=vid_p,
            output_dir=out_dir,
            options=opts.model_dump(),
            webhook_url=webhook_url,
            webhook_secret=webhook_secret,
        )
        worker.enqueue(job_id)
        return _format_job(rec)

    @app.get("/v1/jobs", response_model=list[JobResponse], dependencies=[Depends(verify_auth)])
    def list_jobs(
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[JobResponse]:
        return [_format_job(r) for r in store.list(status=status, limit=limit, offset=offset)]

    @app.get("/v1/jobs/{job_id}", response_model=JobResponse, dependencies=[Depends(verify_auth)])
    def get_job(job_id: str) -> JobResponse:
        rec = store.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _format_job(rec)

    @app.delete("/v1/jobs/{job_id}", response_model=JobResponse, dependencies=[Depends(verify_auth)])
    def cancel_job(job_id: str) -> JobResponse:
        rec = store.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if not store.cancel_if_queued(job_id):
            latest = store.get(job_id)
            cur_status = latest["status"] if latest else rec["status"]
            raise HTTPException(status_code=409, detail=f"Cannot cancel job in state {cur_status!r}")
        return _format_job(store.get(job_id))  # type: ignore[arg-type]

    @app.get("/v1/jobs/{job_id}/artifacts/{filename:path}", dependencies=[Depends(verify_auth)])
    def get_artifact(job_id: str, filename: str) -> FileResponse:
        rec = store.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Job not found")
        # Strict path-traversal guard: allow top-level files or single `person_XX/<file>` subfolder only
        if "\\" in filename or ".." in filename or filename.startswith("/") or filename.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid artifact filename")
        parts = Path(filename).parts
        if len(parts) == 0 or len(parts) > 2 or any(p.startswith(".") or p in ("", ".", "..") for p in parts):
            raise HTTPException(status_code=400, detail="Invalid artifact filename")
        if len(parts) == 2 and not parts[0].startswith("person_"):
            raise HTTPException(status_code=400, detail="Invalid artifact filename")
        out_dir = Path(rec["output_dir"]).resolve()
        target = (out_dir / filename).resolve()
        if not target.is_relative_to(out_dir) or not target.is_file() or target.suffix.lower() not in ALLOWED_ARTIFACT_EXTS:
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(path=str(target), filename=target.name)

    return app
