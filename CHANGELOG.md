# Changelog

All notable changes to `mhr-mocap` are documented here.

## [1.1.0] - 2026-12-22

Dedicated Hand Perception & Stage-C Articulated Hand Optimization Upgrade.

### Improved
- **Hand crop boxes & Flip-TTA outlier rejection (`keypoints.py`):** `hand_boxes_from_mhr70` now filters keypoints by Flip-TTA disagreement and cross-body distance from the wrist, with 3-frame median temporal smoothing.
- **SAM 3D Body hand decoder validity & fusion (`sam3db.py`):**
  - Fixed in-crop visibility check (`pred_keypoints_2d_cropped[:, 21:42]` instead of all 70 body keypoints) and lowered minimum hand crop scale to `28 px`, raising valid hand decoder coverage from `68.6%` to `91.2%` across expressive clips.
  - Anchored SAM hand crops to Sapiens2 clean hand boxes (preventing left/right hand-crop swaps during crossings).
  - Decoupled finger-pose fusion from wrist-angle fusion and fused predicted left/right hand scales (`scale[:, 8:10]`) directly into MHR.
- **3-Stage differentiable optimizer with Stage-C hand & wrist polish (`optimizer.py`):**
  - Validity-interpolated hand pose & 3D finger priors (`interpolate_invalid_frames`) so occluded/invalid frames never corrupt neighboring frames.
  - Added dedicated **Stage C** freezing 100% of body, legs, feet, root, shape, and scale while optimizing the 6 forearm-twist/wrist DOFs (`WRIST_BODY_IDXS`) and all 108 continuous finger DOFs with hand-scale normalized absolute + wrist-relative + phalanx bone-vector 2D losses, validity-weighted anisotropic 3D depth prior, all 54 MHR anatomical hand joint limits, and wrist-relative 3D finger acceleration + jerk smoothness.
  - Verified across **6 expressive dance clips (900 frames, including 2 strictly unseen holdout clips)**: beats ExMR on all 7/7 hand metrics (`-43%` Hand-42 abs, `-53%` wrists, `-27%` finger-rel, `-32%` fingertips, `-13%` 3D finger accel) with **zero regression** on AIST++ 2,635-frame 3D GT.

## [1.0.0] - 2026-12-22

Initial standalone production release of `mhr-mocap` (built on the verified v5 zero-SMPL-X MHR pipeline).

### Added
- **Standalone installable package (`mhr-mocap`)** under `src/mhr_mocap/` with PEP 621 `pyproject.toml`, zero hardcoded host paths, and vendored MIT-licensed MoGe-2 package.
- **Core v5 motion-capture pipeline:**
  - Zero-SMPL-X / zero-MANO differentiable 2-stage Meta MHR PyTorch optimizer.
  - MoGe-2 zero-shot auto-FOV and person-masked floor normal estimation with Bayesian directional fusion.
  - Gravity-anchored masked visual odometry (`pycolmap`) and slide/flight-aware moving-camera world trajectory integration.
  - 3-state (`airborne` / `planted` / `sliding`) foot contact classifier with grazing-angle guards, contiguous planted-segment centroid pinning, and Newton's 1st Law horizontal ballistic flight inertia.
  - Exporters for 55-joint Y-up BVH (`< 0.5 mm` FK fidelity), AMASS `.npz`, ExMR-compatible `results.npz` / `results.pt`, and atomic `run.json`.
- **Production CLI (`mhr-mocap`):** `run`, `batch` (idempotent resume + error isolation + `batch_report.json`), `download` (pinned HF revisions + SHA-256 verification), `doctor` (preflight GPU/binary/package/checkpoint diagnostics), and `serve`, plus structured `--json-logs`.
- **Drop-in ExMR CLI compatibility wrapper** at `tools/demo.py`.
- **FastAPI async GPU job server (`mhr-mocap serve`):** WAL SQLite persistence with startup crash recovery, single-GPU serialized worker queue, streamed multipart uploads, optional constant-time API key auth, strict artifact path-traversal protection, and HMAC-SHA256 signed webhooks with exponential backoff.
- **Deployment & CI:** CUDA 12.8 `Dockerfile`, `docker-compose.yml`, `Makefile`, GitHub Actions CI (`.github/workflows/ci.yml`), standalone test suite (`tests/`), and benchmark verification suite (`docs/BENCHMARKS.md`, `benchmarks/`).
