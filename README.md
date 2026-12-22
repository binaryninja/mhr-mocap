# `mhr-mocap`

**World-grounded differentiable 3D human body, foot, and hand motion capture on Meta MHR.**

`mhr-mocap` reconstructs accurate, floor-grounded, jitter-free 3D full-body + hand motion from monocular RGB video—without requiring SMPL-X or MANO registration files—and exports production **BVH**, **AMASS `.npz`**, **ExMR-compatible `results.npz` / `results.pt`**, and optional **Blender FBX**.

---

## Highlights

- **Zero SMPL-X / MANO required:** Differentiable 2-stage PyTorch optimizer directly over **Meta MHR** (70-keypoint body + feet + hands + 18,439-vertex mesh), exported cleanly to 55-joint BVH / AMASS / 76-joint ExMR-compatible skeletons.
- **Self-calibrating monocular camera & floor:** Zero-shot **MoGe-2** FOV + person-masked scene floor-normal estimation fused via Bayesian directional calibration with body/foot geometry, plus **gravity-anchored visual odometry** for handheld/moving cameras.
- **Physics-aware 3-state contact model:** Separates **airborne**, **planted**, and **sliding** feet (preserving moonwalks/shuffles instead of freezing them) with contiguous planted-segment centroid pinning, Newton's 1st Law horizontal ballistic flight inertia, and grazing-angle guards.
- **Production-ready delivery:**
  - Installable Python package & CLI (`mhr-mocap run | batch | download | doctor | serve`)
  - Self-contained model downloader with pinned revisions & SHA-256 verification
  - Resumable, failure-isolated batch processor (`batch_report.json` + per-clip `error.json`)
  - **FastAPI async GPU job server** with WAL SQLite persistence, single-GPU worker queue, streamed multipart upload, optional API key auth, and **HMAC-SHA256 signed webhooks**
  - Drop-in ExMR CLI compatibility wrapper (`tools/demo.py`)
  - CUDA 12.8 `Dockerfile`, `docker-compose.yml`, and GitHub Actions CI

---

## Verified Benchmark Summary

Evaluated across **5,546 real 3D ground-truth frames** (AIST++ & ASPset-510, including 12 strictly unseen holdout clips), **6 real dance clips vs ExMR** (held-out RTMW-x + optical flow), and **moving-camera 3D GT & handheld video**. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and raw JSONs under [`benchmarks/`](benchmarks/).

### 1. Real 3D Ground Truth (`autoK` uses ZERO ground-truth intrinsics or extrinsics)

| Benchmark | Method | MPJPE ↓ | PA-MPJPE ↓ | W-MPJPE₁₀₀ ↓ | WA-MPJPE₁₀₀ ↓ | RTE (% dist) ↓ | W-ACC ↓ | Tilt ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **AIST++ `pose_test`** (10 genres, 2,635 f) | `SAM3DB_Raw` *(GT K+R)* | 79.34 | 33.94 | 123.19 | 84.72 | 2.40% | 31.41 | — |
| | **`mhr-mocap` (`autoK`)** | **78.06** | **32.42** | **86.42** *(-29.8%)* | **69.05** | **1.49%** *(-35.5%)* | **5.49** *(5.7×)* | **0.97°** |
| | **`mhr-mocap` (`knownK`)** | **75.85** | **32.11** | **84.29** *(-31.6%)* | **68.18** | **1.65%** | **5.48** *(5.7×)* | **0.92°** |
| **ASPset-510 Combined** (24 Vicon clips, 2,911 f) | `SAM3DB_Raw` *(GT K+R)* | 62.41 | 39.24 | 337.22 | 222.35 | 7.12% | 74.41 | — |
| *(12 dev + 12 strictly unseen holdout)* | **`mhr-mocap` (`autoK`)** | **61.23** | **39.08** | **214.40** *(-36.4%)* | **110.56** *(-50.3%)* | **2.89%** *(2.5×)* | **8.58** *(8.7×)* | **1.97°** |
| | **`mhr-mocap` (`knownK`)** | **60.73** | **38.91** | **201.46** *(-40.3%)* | **115.21** *(-48.2%)* | **3.05%** | **8.65** *(8.6×)* | **1.91°** |

### 2. Real Dance vs ExMR & Moving Camera

| Suite | Metric Comparison (`mhr-mocap` vs Baseline) |
|---|---|
| **6-Clip Dance vs ExMR** (1,258 f, held-out RTMW-x) | All **`8.59`** vs `14.68 px` (**-41%**), Feet **`8.23`** vs `15.27 px` (**-46%**), Legs **`10.14`** vs `19.64 px` (**-48%**), Foot Drift **`4.32`** vs `11.98 cm` (**-64%**), Skate **`0.430`** vs `0.518 m/s` (**6/6 clips**), Gravity **`0.77°`** vs `1.88°`, Floor Pen **`0.00 mm`** |
| **Moving-Camera 3D GT** (7° VO drift + 0.8 m dolly) | W-MPJPE₁₀₀ **`94.1 mm`** (vs `344.1`, **-73%**), WA-MPJPE₁₀₀ **`56.3 mm`** (**-68%**), RTE **`3.09%`** (**3.1×**), End Tilt **`0.32°`** (vs `4.10°`) |
| **Handheld Real Video** (`300 f`, moving camera) | Floor Residual **`13.95 mm`** (vs `25.04 mm`, **-44%**) |

---

## Architecture

```mermaid
flowchart LR
    V["Input Video<br/>(ffmpeg / ffprobe)"] --> T["YOLO11 + ByteTrack<br/>Primary Person Track"]
    V --> S["MoGe-2 Scene Calib<br/>Auto-FOV + Masked Floor Normal"]
    V --> C["pycolmap Masked VO<br/>+ Gravity Anchoring"]
    T --> K["Sapiens2-1B<br/>70-kp Whole-Body + Flip-TTA"]
    T --> M["SAM 3D Body (DINOv3)<br/>Per-Frame MHR + Hands"]
    S & C & K & M --> G["Bayesian Floor Calibration<br/>+ 3-State Contact Classifier<br/>(air / planted / sliding)"]
    G --> O["2-Stage Differentiable<br/>MHR PyTorch Optimizer<br/>(Segment Pin + Ballistic Flight)"]
    O --> W["World Grounding<br/>& Slide/Flight Integration"]
    W --> E["Exporters<br/>BVH · AMASS · results.npz/.pt · MP4"]
```

---

## Installation

### Requirements
- Linux with NVIDIA CUDA GPU (`>= 12 GB VRAM` recommended; tested on CUDA 12.8 + PyTorch 2.8)
- Python `3.11` or `3.12`
- `ffmpeg` and `ffprobe` on `PATH`

### Install from Source

```bash
# 1. Install PyTorch with CUDA 12.8
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

# 2. Install mhr-mocap (include [server] for FastAPI REST API)
pip install -e ".[server]"

# 3. Install upstream vision model packages
pip install --no-build-isolation "sapiens2 @ git+https://github.com/facebookresearch/sapiens2.git@7e5bae88456ac418ff0e58e74106c9fe192055d4"
pip install --no-deps "sam-3d-body @ git+https://github.com/facebookresearch/sam-3d-body.git"

# Optional: GPU mesh overlay rendering
pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
```

### Download Models & Run Preflight Check

Meta's `facebook/sapiens2-pose-1b` and `facebook/sam-3d-body-dinov3` repositories on HuggingFace are gated; request access on HuggingFace and authenticate first (`huggingface-cli login` or `export HF_TOKEN=...`).

```bash
# Download and SHA-256 verify all required checkpoints (~6 GB total)
mhr-mocap download --verify

# Verify GPU, binaries, Python packages, and checkpoint integrity
mhr-mocap doctor
```

If you already have local checkpoints (e.g. from an existing ExMR checkout), point `mhr-mocap` to them via environment variables:

```bash
export MHR_MOCAP_CHECKPOINT_DIR=/path/to/checkpoints
export SAM_3D_BODY_ROOT=/path/to/sam-3d-body   # optional if installed in site-packages
```

---

## CLI Usage

### Single Video (`mhr-mocap run`)

```bash
# Static camera dance/sports clip (accurate mode, 30 fps export)
mhr-mocap run clip.mp4 -o outputs/clip -s --export-fps 30 --no-render

# Moving / handheld camera with time trim
mhr-mocap run handheld.mp4 -o outputs/handheld --start 0:05 --end 0:18 --mode balanced

# Known 35mm-equivalent focal length
mhr-mocap run studio.mp4 -o outputs/studio -s --f-mm 35.0
```

Modes:
- `accurate` *(default)*: `yolo11x`, Sapiens2 `1024x768`, flip-TTA, full hand decoder, `110 + 130` optimizer iterations.
- `balanced`: `yolo11m`, Sapiens2 `1024x768`, no flip-TTA, full hand decoder, `95 + 110` optimizer iterations.
- `fast`: `yolo11m`, Sapiens2 `576x432`, body-only SAM 3D Body, `70 + 80` optimizer iterations.

### Batch Processing (`mhr-mocap batch`)

Idempotent resume skips already-completed clips (`run.json` + `results.npz` + `<stem>.bvh`), isolates per-clip failures to `error.json`, and writes an atomic `batch_report.json`:

```bash
# Process all videos in a folder (re-run safely to resume)
mhr-mocap batch ./videos -o ./batch_out --mode accurate -s --no-render

# Or pass a .txt / .json manifest
mhr-mocap batch manifest.json -o ./batch_out --json-logs
```

### ExMR Drop-In Wrapper (`tools/demo.py`)

```bash
python tools/demo.py --video clip.mp4 --output_dir outputs/clip -s --no_render --export_fps 30
```

---

## Production REST API & Webhook Server

Start the serialized single-GPU async job server backed by persistent WAL SQLite:

```bash
export MHR_MOCAP_API_KEY="your-secret-api-key"
mhr-mocap serve --host 0.0.0.0 --port 8080 --work-dir ./jobs
```

### Endpoints

| Method & Path | Description |
|---|---|
| `GET /health` | Liveness probe, version, queue depth, active job ID |
| `GET /ready` | Readiness probe running `doctor` checks (`200` ready / `503` not ready) |
| `POST /v1/jobs/upload` | Streamed multipart video upload (`file`, `options_json`, `webhook_url`, `webhook_secret`) |
| `POST /v1/jobs` | Submit job by `video_url` (or `video_path` when started with `--allow-local-paths`) |
| `GET /v1/jobs` | List jobs (filter by `?status=queued\|running\|completed\|failed\|cancelled`) |
| `GET /v1/jobs/{job_id}` | Poll job status, stage, live progress (`0.0..1.0`), diagnostics, and `artifact_urls` |
| `DELETE /v1/jobs/{job_id}` | Cancel a `queued` job |
| `GET /v1/jobs/{job_id}/artifacts/{filename}` | Stream generated artifacts (`.npz`, `.pt`, `.bvh`, `.json`, `.mp4`, `.fbx`) |

### Submit a Job with Signed Webhook

```bash
curl -X POST http://localhost:8080/v1/jobs/upload \
  -H "X-API-Key: your-secret-api-key" \
  -F "file=@dance.mp4" \
  -F 'options_json={"mode":"accurate","static_cam":true,"export_fps":30}' \
  -F "webhook_url=https://api.example.com/hooks/mocap" \
  -F "webhook_secret=whsec_12345"
```

Every webhook callback includes `X-MHR-Mocap-Event` (`job.completed` or `job.failed`), `X-MHR-Mocap-Job-Id`, and `X-MHR-Mocap-Signature: sha256=<hex>` computed as `HMAC-SHA256(webhook_secret, raw_body)`.

---

## Docker & `docker-compose`

```bash
# Build CUDA 12.8 image
docker compose build

# Download checkpoints into persistent `mocap-cache` volume
HF_TOKEN=hf_xxx docker compose --profile setup run --rm download

# Start production API server on port 8080
MHR_MOCAP_API_KEY=changeme docker compose up -d server

# Check readiness
curl http://localhost:8080/ready
```

---

## Output Artifacts

Each processed clip writes:
- `<stem>.bvh` — 55-joint Y-up centimeter BVH (verified `< 0.5 mm` FK accuracy; Blender-ready)
- `<stem>_amass.npz` — AMASS-compatible motion (`poses (T, 165)`, `trans (T, 3)`, `betas (16,)`, `mocap_frame_rate`)
- `results.npz` & `results.pt` — Full ExMR-compatible arrays (`smplx_global_*`, `smplx_incam_*`, `joints_global (T, 76, 3)`, `K_fullimg`, `R_c2w`, `t_c2w`, `foot_contact`, `foot_state`, `is_flight`, `mhr_*`)
- `run.json` — Atomic run metadata, resolved options, timings, and quality diagnostics
- `overlay.mp4` — Optional 2D mesh reprojection overlay (when `nvdiffrast` is installed and `--no-render` is not set)

---

## Licensing

`mhr-mocap`'s original code is licensed under **Apache-2.0** ([LICENSE](LICENSE)). Downstream model weights and third-party libraries carry their own upstream licenses (including **YOLO11 AGPL-3.0**, **SAM 3D Body SAM License**, **Sapiens2**, **MHR Apache-2.0**, and vendored **MoGe-2 MIT**). Review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before commercial redistribution.
