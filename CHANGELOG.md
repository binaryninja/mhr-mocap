# Changelog

All notable changes to `mhr-mocap` are documented here.

## [1.4.0] - 2026-12-26

ComfyUI Control Pass Exporter, Server Security Hardening, and Public Release Preparation.

### Added
- **ComfyUI control pass exporter (`mhr-mocap comfyui`, `comfyui.py`):** Exports frame-accurate, globally depth-normalized 3D conditioning videos directly from completed single- or multi-person runs: SCAIL-2 shaded mesh drive (`scail2_drive.mp4`), exact pure-RGB identity mask (`scail2_mask.mp4`, supporting Animation & Replacement modes), inverse Z-buffer depth (`depth.mp4`), camera-space surface normals (`normal.mp4`), Z-sorted 3D-projected OpenPose + 42-joint hands (`openpose.mp4`), and per-person binary masks (`person_XX_mask.mp4`), plus `comfyui_manifest.json`.
- **Stage progress logging** during shoe optical flow, multi-person optimization stages, and export (`pipeline.py`, `optimizer.py`).
- **Release & community documentation:** Added `SECURITY.md` and `CONTRIBUTING.md`.

### Security
- **SSRF & redirect protection (`server.py`, `cli.py`):** `video_url` downloads and `webhook_url` callbacks now resolve DNS and block loopback, private, link-local, multicast, and reserved IP targets (including across HTTP redirects) by default. Opt in for trusted internal networks via `allow_private_urls=True` / `--allow-private-urls`.
- **Atomic SQLite job state transitions (`server.py`):** Replaced check-then-act cancellation and worker claim logic with atomic `claim_queued` / `cancel_if_queued` `UPDATE ... WHERE status='queued'` queries, added explicit column allowlisting in `JobStore.update()`, and added `end > start` validation to `JobOptionsSchema`.

### Fixed
- **Zeroed SMPL-X/AMASS `betas` parity (`mapping.py`):** Fixed `extract_canonical_smplx_params` copying raw MHR shape coefficients into SMPL-X/AMASS `betas` (MHR's 45-D shape space is incompatible with SMPL-X PCA betas; native MHR shape remains under `mhr_shape`).
- **Unified cache directory (`mhr_model.py`):** `MHRBodyModel` head-buffer cache now uses `default_cache_dir()` so `MHR_MOCAP_CACHE_DIR` (including Docker `/cache`) is respected.
- **Atomic video writer cleanup & multi-GPU device support (`render.py`, `comfyui.py`, `pipeline.py`):** `_FfmpegWriter.close(commit=False)` now removes temporary `.tmp.mp4` files on exception instead of committing truncated videos; `render_videos` / `render_multi_person_videos` now respect `options.device` instead of hardcoding `.cuda()`.
- **Display-rotation & VFR video handling (`video.py`):** `probe_video` now swaps `width`/`height` for 90°/270° rotated videos, and `extract_frames` normalizes strongly variable-frame-rate clips to constant `avg_frame_rate`.
- **Long-video chunked smoothing & hand-entry guard (`optimizer.py`):** Eliminated double-smoothing on videos exceeding `chunk_size` (512 frames) and required observed neighbor frames before attenuating 1-frame finger teleport spikes.
- **OpenCV package version detection (`doctor.py`):** Checks `opencv-python-headless` before `opencv-python`.

### Changed
- **Trimmed unused vendored MoGe-2 files & defaulted `nvdiffrast` opt-in in Docker:** Removed unused `gradio_3d_viewer` (1.3 MB `three.module.js`), `train`, `test`, and `scripts` folders from `src/mhr_mocap/third_party/moge_pkg/`; changed `Dockerfile` `ARG INSTALL_NVDIFFRAST` default from `1` to `0` due to `nvdiffrast`'s non-commercial license; updated `THIRD_PARTY_LICENSES.md` with exact Sapiens2, DINOv2, and `utils3d` attributions.

## [1.3.0] - 2026-12-23

Multi-Person Coupled Scene Capture & Permissive Detector/Tracker Upgrade (Zero AGPL Dependencies by Default).

### Added
- **Multi-person coupled 3D capture (`--multi-person`, `--max-people N`, `Options(multi_person=True)`):**
  - Default remains single-person (`max_people=1, multi_person=False`) for 100% drop-in ExMR backwards compatibility.
  - Multi-person mode outputs shared scene artifacts (`scene.json`, `results_multi.npz`, combined Z-buffered multi-color `<stem>_incam.mp4` / `<stem>_global.mp4` / `<stem>_incam_global.mp4`) plus per-person ExMR-compatible subfolders (`person_00/`, `person_01/`, ...) containing `results.npz`, `results.pt`, `<stem>_pXX.bvh`, and `<stem>_pXX_amass.npz` expressed in **ONE exact shared Y-up world coordinate frame** (verified `< 0.001 mm` shared-world BVH-to-NPZ separation parity).
  - **Shared floor calibration (`calibrate_shared_floor_and_gravity` in `ground.py`):** Pools standing sole clouds across all visible people to calibrate ONE shared floor plane `(up_cam, floor_d)` with wider spatial baseline.
  - **Cross-person 2D foreground-occlusion attenuation (`compute_cross_person_occlusion_weights` in `optimizer.py`):** Attenuates background-person keypoints that overlap a closer foreground person's body box (especially keypoints snapped onto the foreground person or exhibiting high Flip-TTA error), preventing limb-snapping during crossings.
  - **Joint GPU inter-person 3D collision avoidance (`compute_interperson_collision_loss`, `refine_multi_person_joint`, `optimize_multi_person_scene` in `optimizer.py`):** Differentiable 16-sphere anatomical body-volume separation on co-visible frames locked onto the shared floor plane (zero perturbation / zero overhead when people do not penetrate; toggleable via `--no-interperson-collision`).
  - **Shared static & moving-camera world transform (`compute_shared_world_transform` in `world.py`):** Produces ONE physical camera trajectory `(R_c2w, t_c2w)` shared across every person (in moving-camera mode, pools grounded feet across all active people so one dancer jumping stays anchored by other grounded dancers; velocity smoothing eliminates ramp endpoint lag).
  - **Multi-person masked scene & camera estimation (`scene_calib.py`, `camera.py`, `ground.py`):** Masks out ALL active people simultaneously from MoGe-2 floor RANSAC, background verticals, camera shake, pycolmap VO, and static shoe-flow background models.
  - **Sparse active-frame inference (`keypoints.py`, `sam3db.py`):** Skips GPU inference on frames where a person is absent (`valid_mask=False`), loading Sapiens2-1B and SAM 3D Body weights once across all `N` people.
  - **Single-pass GPU Z-buffered multi-color renderer (`render_multi_person_videos` in `render.py`):** Rasterizes all active person meshes together in one `nvdiffrast` pass with a high-contrast colorblind-friendly palette for exact pixel-level cross-person occlusion and combined floor shadows.
  - **Multi-person batch resume & FastAPI nested artifact streaming (`batch.py`, `server.py`):** Supports `multi_person`/`max_people` options, `scene.json` resume checks, and safe `person_XX/<file>` artifact streaming with strict path-traversal protection.

### Changed
- **Replaced AGPL `YOLO11` (`ultralytics`) + `lap` with permissive pure-PyTorch detection & pure-Python ByteTrack (`tracker.py`, `pyproject.toml`, `assets.py`, `doctor.py`, `downloader.py`):**
  - Default detector is now `torchvision`'s **Faster R-CNN ResNet50-FPN v2** (`fasterrcnn_v2` / `fasterrcnn_v2_fast`, **BSD-3-Clause**, pure PyTorch CUDA BF16) paired with a self-contained pure-Python 2-stage Kalman ByteTrack tracker (`scipy.optimize.linear_sum_assignment`, **BSD-3-Clause**) with person-aware NMS (nested torso/shoe sub-box + merged-pair suppression), HSV torso appearance-assisted tracklet stitching, and post-tracking shadow-track deduplication.
  - Verified single-person parity vs legacy `yolo11x` on real dance (`0.9714` box IoU, `0.51 px` mean 2D joint diff, `3.18 mm` mean 3D world joint diff; `2.92 vs 2.96 px` reprojection error).
  - Removed `ultralytics` and `lap` from required dependencies in `pyproject.toml` (optional extras `rtdetr` for Apache-2.0 RT-DETRv2 and `yolo-legacy` for opt-in legacy YOLO11 remain available).
  - Expanded standalone unit test suite to `28/28` passing tests covering crossing multi-person tracking, occlusion recovery, variable spans, person-aware NMS, multi-box floor masking, shared floor calibration, foreground-occlusion attenuation, differentiable 3D collision resolution, shared static/moving world frames, and multi-person CLI/batch/server contracts.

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
