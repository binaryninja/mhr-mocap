# Changelog

All notable changes to `mhr-mocap` are documented here.

## [1.2.0] - 2026-12-23

Comprehensive Weakness Audit, Algorithmic Upgrades, Speedups, and Multi-Video CUDA Stability Release.

### Improved
- **Anatomical elbow mapping (`mapping.py`, `pipeline.py`):** Maps `left_elbow`/`right_elbow` in `extract_76_joints` to MHR-70 anatomical elbow centers (`kps70[:, 7:9]`), removing the `~15–16 mm` lateral offset of MHR's internal `l_lowarm`/`r_lowarm` pivot while passing `use_skel_pivots=True` for BVH rest offsets (`< 0.5 mm` FK parity preserved). Cuts real-dance held-out `RTMW-x` arm error from `10.72 → 9.08 px` (`-41%` vs ExMR) and improves `PA-MPJPE` across AIST++ (`-0.84 mm`) and ASPset-510 (`-1.16 mm`).
- **Geometry-adaptive 3D point-plane RANSAC floor calibration (`scene_calib.py`):** Adds deterministic vectorized 3D RANSAC + Huber-SVD floor plane fitting on MoGe-2's person-masked 3D point cloud, fused with the surface-normal median using pure physical geometry (`span_z` depth baseline and `ang_mad` normal dispersion). Cuts floor tilt across both AIST++ indoor (`0.97° → 0.85°` autoK, `0.92° → 0.79°` knownK; `gBR` `2.56° → 0.62°`) and ASPset-510 outdoor (`1.97° → 1.53°` autoK, `1.91° → 1.51°` knownK; `-22%`).
- **Balanced hip keypoint weight, distant-camera depth convergence & matched global smoothness (`optimizer.py`):**
  - Lowers hip 2D keypoint role weight (`1.25 → 0.40`) to prevent Sapiens2's external iliac-crest hip convention from pulling MHR's internal pelvis upward relative to ankles (`-2.36 mm` AIST++ ankles, `-1.85 mm` AIST++ `W-MPJPE₁₀₀`).
  - Raises perspective distance LR scaling cap (`z_lr_scale`: `2.0 → 4.0`, Stage-B `cam_t` LR `0.018 * z_lr_scale`) so distant `15–20 m` athletes converge cleanly within 130 iterations (`-10.9 mm` combined ASPset-510 `W-MPJPE₁₀₀`, `-8.2 mm` on strictly unseen holdout).
  - Refines matched smooth global FK polish (`smooth_global_s = 0.045`, keeping `smooth_incam_s = 0.016` crisp), flipping real-dance global acceleration (`11.43 → 10.52 m/s²` vs ExMR `11.01`) and global jerk (`196.8` vs ExMR `214.1`) to beat ExMR on all 6/6 clips.
- **Hands v1.2 guards & 2-frame wrist despiking (`optimizer.py`):**
  - Adds `despike_wrist_body_pose` to suppress isolated 1–2 frame SAM 3D Body forearm-twist/wrist Euler flips.
  - Adds cross-hand swap rejection, tighter soft anatomical span gating (`1.45×` ramp, `1.85×` cutoff), 1-frame wrist-relative teleport spike attenuation, and stronger Stage-C 3D finger smoothness (`w_hand_acc_3d=115k`, `w_hand_jerk_3d=140k`). Cuts combined 6-clip 3D finger jerk by `-19.5%` (`285.4 → 229.8 m/s³`, `-23%` vs ExMR) and beats ExMR on **all 7/7 metrics across all 6/6 clips** (including both strictly unseen holdouts).
- **Moving-camera dolly velocity compensation during airborne flight (`world.py`):** Estimates smooth low-frequency world camera dolly velocity (`dp_world - dp_cam`) from grounded steps and applies it to ungrounded/flight steps. Cuts synthetic moving-camera `W-MPJPE₁₀₀` `94.13 → 80.95 mm` (`-14%`), `RTE` `3.09% → 2.85%`, and restores world travel from `1.69 → 1.835 m` (vs `1.856 m` GT).
- **Cropped-leg / upper-body automatic visibility guard (`ground.py`, `optimizer.py`):** Adds `has_visible_feet` so waist-up / cropped-leg clips skip floor-plane fitting and Stage-B foot grounding instead of hallucinating contacts on off-screen feet.

### Performance & Reliability
- **68.9× faster shoe optical flow (`ground.py`):** Vectorized cropped shoe-union ROI background median (`np.nanmedian` instead of full-frame `np.ma.median`) and padded local-crop pyramidal LK (`84.3 s → 1.22 s` on 1080p clips, `0.0004 px` median diff).
- **53× faster warm `MHRBodyModel` startup (`mhr_model.py`):** Disk-caches the ~12 MB extracted MHR head buffers under `~/.cache/mhr_mocap/` keyed by `(path, size, mtime)`, cutting warm load from `8.0 s → 0.15 s`.
- **Fixed multi-video Blackwell/CUDA 12.8 `CUBLAS_STATUS_INTERNAL_ERROR` & silent GEMM corruption (`tracker.py`, `pipeline.py`, `scene_calib.py`):** Added `_preserve_cublas_workspace()` around Ultralytics `YOLO` import/tracking to prevent mid-process `CUBLAS_WORKSPACE_CONFIG=":4096:8"` mutation after cuBLAS handles are active, plus explicit `torch.cuda.synchronize()` before `torch.cuda.empty_cache()`. Verified across 16 consecutive videos in a single process.
- **Improved ByteTrack ID stitching (`tracker.py`):** Checks all person detections on missing frames by max IoU rather than only the single largest box.
- **Stabilized async webhook test (`tests/test_server.py`)** and added unit tests for all v1.2 upgrades (`22/22` passing).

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
