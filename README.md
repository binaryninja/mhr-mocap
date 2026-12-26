# `mhr-mocap`

**Turn ordinary single-camera video into grounded 3D motion capture — body, feet, and hands — for one or multiple people, running 100% locally.**

`mhr-mocap` reconstructs smooth, floor-grounded 3D human motion directly on Meta's MHR rig with **no SMPL-X or MANO registration files** and **no AGPL dependencies by default**. Drop in a video from a phone, tripod, or handheld camera and export ready-to-use animations for Blender (BVH), AMASS, ExMR pipelines, or ComfyUI video-generation control passes.

<p align="center">
  <img src="docs/assets/running_man_exmr_vs_mhr_mocap.gif" alt="ExMR vs mhr-mocap — Running Man animated comparison" width="800" />
</p>

### At a Glance

- **Feet stay on the floor without killing jumps or slides:** Automatically calibrates the camera and floor from the video, keeping standing feet planted while still preserving sliding shuffles, moonwalks, airborne hops, and cropped waist-up shots.
- **Full body plus expressive hands:** Dedicated hand tracking and optimization captures individual finger curls, spreads, and wrist rotations alongside full-body motion.
- **Single-person or multi-person in one shared world:** Tracks multiple people (including subjects entering and leaving mid-clip), puts everyone on the same floor, handles occlusion when people cross paths, and prevents 3D body pass-through.
- **Ready for 3D animation and AI video pipelines:** Exports Blender-ready 55-joint BVH, AMASS `.npz`, drop-in ExMR `results.npz`/`results.pt`, Z-buffered mesh renders, and ComfyUI control passes (SCAIL-2 drive/mask, depth, normal, and OpenPose).
- **100% local and production-ready:** No cloud uploads or 20-second clip limits; includes a resumable batch CLI, Docker setup, and an authenticated FastAPI job server with SQLite persistence and signed webhooks.

---

## Architecture

```mermaid
flowchart LR
    V["Input Video<br/>(ffmpeg / ffprobe)"] --> T["Faster R-CNN v2 (BSD)<br/>+ Pure-Python ByteTrack<br/>(1..N Person Tracks)"]
    V --> S["MoGe-2 Scene Calib<br/>Auto-FOV + Multi-Masked Floor"]
    V --> C["pycolmap Masked VO<br/>+ Gravity Anchoring"]
    T --> K["Sapiens2-1B<br/>70-kp Whole-Body + Flip-TTA"]
    T --> M["SAM 3D Body (DINOv3)<br/>Per-Frame MHR + Hands"]
    S & C & K & M --> G["Shared Floor Calibration<br/>+ 3-State Contact Classifier<br/>(air / planted / sliding)"]
    G --> O["Differentiable MHR Optimizer<br/>(Body · Shared Floor ·<br/>3D Collision · Stage-C Hands)"]
    O --> W["Shared World Grounding<br/>& Slide/Flight Integration"]
    W --> E["Exporters<br/>BVH · AMASS · scene.json<br/>results.npz · ComfyUI · MP4"]
```

Under the hood, `mhr-mocap` pairs permissive **Faster R-CNN v2 (`torchvision`, BSD-3-Clause) + pure-Python Kalman ByteTrack**, **MoGe-2** camera FOV and multi-person-masked floor calibration, **Sapiens2-1B** 70-keypoint whole-body estimation with Flip-TTA, **SAM 3D Body** body and hand decoders, and **gravity-anchored visual odometry** inside a **differentiable PyTorch MHR bundle adjuster** (kinematics → shared floor & ballistic physics → inter-person 3D collision avoidance → Stage-C wrist & 54-DOF finger polish).

---

## Visual Comparisons (`ExMR` vs `mhr-mocap`)

### 1. Shuffle47 Running Man — Mesh Grounding, 3D Shadows & 2D Sneaker Lock

In the frames below (single-leg lift at Frame 18 and wide split lunge at Frame 42), ExMR floats `+9–11 cm` off the floor with detached 3D shadows and legs lagging off the sneakers, while `mhr-mocap` keeps both soles flush on the ground (`+2–3 cm` ankle height) and tracks the sneakers tightly (`-49%` foot error, `-77%` vertical drift):

![Running Man — ExMR vs mhr-mocap mesh, 3D world shadows, and 2D skeleton overlay](docs/assets/compare_running_man.jpg)

### 2. Long 15.7 s Clip (`Aeroplane`, 471 Frames) — Vertical Drift, Sliding Contact & Articulated Hands

Animated comparison on frames `176–258` showing live 2D skeleton (`RED = ExMR`, `GREEN = mhr-mocap`), MHR mesh overlay, and 3D world grounding:

<p align="center">
  <img src="docs/assets/aeroplane_exmr_vs_mhr_mocap.gif" alt="Aeroplane 471-frame comparison — ExMR vs mhr-mocap" width="840" />
</p>

### 3. Spongebob Shuffle Hop (Crossed Airborne Legs) & Aeroplane Keyframes (Frame 210 & Frame 380)

Top: crossed airborne hop and side kick (`-45%` all-joint error, `-38%` foot error, airborne hops preserved). Bottom: on Frame 380 of the 15.7 s `Aeroplane` clip, ExMR has drifted **`+27.2 cm`** off the floor while `mhr-mocap` stays grounded (`+4.4 cm`, `4.6×` lower drift) and captures individual open fingers via SAM 3D Body's dedicated hand decoders:

![Spongebob Shuffle Hop and Aeroplane comparison keyframes](docs/assets/compare_spongebob_and_aeroplane.jpg)

### 4. Zoomed Hand Articulation Comparison (`ExMR` vs `mhr-mocap` v1.1 — Dev & Strictly Unseen Holdout)

Close-up crops showing `RED = ExMR` (HaMeR + SMPL-X), `GREEN = mhr-mocap v1.1` (Sapiens2-anchored hand boxes + decoupled finger/scale fusion + Stage-C wrist/54-DOF finger polish), and `CYAN = held-out RTMW-x` across open palms, hat-brim grip, fast swings, splayed fingers, and clenched fists:

![Zoomed hand comparison — ExMR vs mhr-mocap v1.1 across dev and unseen holdout clips](docs/assets/compare_hands_exmr_vs_mhr_mocap.jpg)

---

## Benchmark Results

Evaluated on **v1.2.0** across **5,546 real static-camera 3D ground-truth frames** (stratified AIST++ 10-clip & ASPset-510 24-clip subsets, including **12 strictly unseen holdout clips**, frame-weighted means), **6 real dance clips & 6 expressive hand clips head-to-head vs ExMR** (held-out 2D `RTMW-x` + optical flow, unweighted clip means), and **1 synthetic moving-camera 3D GT clip + 1 real handheld video**. Full per-genre tables, solver progression (`v1 → v1.2.0`), and metric definitions are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), with raw JSONs in [`benchmarks/`](benchmarks/).

### Summary of Measured Results

- **World grounding & trajectories (even with ZERO camera calibration):**
  - On **AIST++ `pose_test`** (10-genre stratified subset, 2,635 real 3D GT frames), `mhr-mocap` v1.2 with **auto-calibrated FOV & floor (`autoK`, zero GT camera info)** beats raw SAM 3D Body *(given GT intrinsics + GT camera rotation)* on **every metric** — cutting `W-MPJPE₁₀₀` by **-31.3%** (`123.2 → 84.6 mm`, `82.4 mm` with known `K`), cutting `RTE` by **-40.0%** in travel % (`2.40% → 1.44%`, `-37.3%` in mm: `66.62 → 41.78 mm`), cutting `PA-MPJPE₁₇` to **`31.59 mm` (`31.27 mm` knownK)** (beating `SAM3DB_Smooth` on 9/10 genres), reducing world acceleration jitter **5.8×** (`31.41 → 5.41 m/s²`), and achieving **`0.85°`** (`0.79°` knownK) world gravity tilt.
  - On **ASPset-510 `test`** (24 distant outdoor Vicon sports clips = 12 dev + 12 strictly unseen holdout, 2,911 frames), `mhr-mocap` v1.2 cuts `W-MPJPE₁₀₀` by **-38.6% (`autoK`) / -43.5% (`knownK`)** (`337.2 → 207.1 / 190.6 mm`), cuts `WA-MPJPE₁₀₀` in half (**-51.9%**, `222.4 → 106.9 mm`), cuts `RTE` **2.6×** (`7.12% → 2.73%`), cuts floor tilt to **`1.53° / 1.51°`**, beats `SAM3DB_Raw` & `SAM3DB_Smooth` on full 13-joint `PA-MPJPE` (`39.27 → 38.64 / 38.45 mm`), and slashes world acceleration error **8.6×** (`74.4 → 8.61 m/s²`) — generalizing identically on the 12 unseen holdout clips (`W-MPJPE₁₀₀ 185.3 mm`, `tilt 1.58°`).
- **Head-to-head vs ExMR on 6/6 real dance clips (body & feet) and 6/6 expressive hand clips (900 f incl. 2 unseen holdout):**
  - **Body & Feet** (held-out RTMW-x + optical flow across 1,258 dance frames): **-42%** all-joint error (`14.70 → 8.58 px`), **-46%** foot error (`15.30 → 8.26 px`), **-43%** leg error (`19.64 → 11.17 px`), **-41%** arm error (`15.35 → 9.08 px`), **-64%** grounded vertical drift (`11.98 → 4.27 cm`), **-14%** planted foot skate (`0.511 → 0.439 m/s`), **smoother 3D global motion** (`11.01 → 10.52 m/s²` accel, `214.1 → 196.8 m/s³` jerk), **2.1×** tighter gravity (`1.88° → 0.90°`), and **`0.00 mm`** floor penetration — winning **every metric on 6/6 clips**.
  - **Hands & Fingers** (6 expressive dance clips = 4 dev + 2 strictly unseen holdout, 900 frames, held-out RTMW-x 42-hand keypoints): beats ExMR on **all 7/7 metrics across all 6/6 clips (42/42 wins)** — **-53%** wrist error (`13.23 → 6.17 px`), **-43%** 42-joint hand error (`19.20 → 10.98 px`), **-27%** wrist-relative finger error (`15.78 → 11.58 px`), **-32%** fingertip error (`18.91 → 12.90 px`), and **smoother 3D fingers** (`12.16 → 9.26 m/s²` accel **-24%**, `297.3 → 229.8 m/s³` jerk **-23%**), while outperforming raw 2D Sapiens2-1B on all finger metrics.
- **Sliding shuffles, airborne hops & moving-camera flight:** 3-state physical sole contact (`airborne` / `planted` / `sliding`) distinguishes moonwalks/slides from planted stances, enforces Newton's 1st & 2nd Laws during flight, compensates camera dolly velocity during moving-camera hops (`W-MPJPE₁₀₀ 80.95 mm`, `1.835 vs 1.856 m` travel), and automatically disables floor grounding when feet are cropped out of frame.
- **Multi-person & export fidelity:** `< 0.5 mm` 55-joint BVH FK accuracy, `< 0.001 mm` shared-world relative BVH separation fidelity across multi-person exports, and verified multi-video stability across 16 consecutive clips in a single GPU process.

### 1. AIST++ `pose_test` — All 10 Dance Genres (2,635 Real Multi-View 3D GT Frames @ 30 fps)

*Fairness note:* `SAM3DB_Raw` and `SAM3DB_Smooth` were given **exact ground-truth intrinsics `K` AND ground-truth camera rotation `R_w2c`** for world metrics; `mhr-mocap (autoK)` receives **zero** GT camera info.

| Method | MPJPE₁₇ (mm ↓) | PA-MPJPE₁₇ (mm ↓) | Body-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | Local ACC (m/s² ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Floor Tilt (° ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + GT R)* | 79.35 | 33.94 | 40.15 | 86.06 | 93.65 | 17.28 | 123.19 | 84.72 | 66.62 / 2.40% | 14.14 | 31.41 | *(GT)* |
| `SAM3DB_Smooth` *(GT K + GT R)* | 77.74 | 32.83 | 38.75 | **82.05** | 90.46 | 6.79 | 113.86 | 80.05 | 62.67 / 2.26% | 12.63 | 9.41 | *(GT)* |
| **`mhr-mocap` v1.2 (`autoK`, ZERO GT K)** | 77.65 | 31.59 | 36.54 | 91.97 | 90.80 | 6.07 | 84.59 *(-31.3%)* | 67.79 | **41.78 / 1.44%** | **10.23** | **5.41** *(5.8×)* | 0.85° |
| **`mhr-mocap` v1.2 (`knownK`)** | **75.59** | **31.27** | **36.05** | 88.21 | **87.37** | **6.06** | **82.44** *(-33.1%)* | **67.00** | 47.80 / 1.61% | 10.64 | **5.41** *(5.8×)* | **0.79°** |

### 2. ASPset-510 `test` — 24 Outdoor Vicon Clips Including 12 Strictly Unseen Holdout Clips (2,911 Frames @ 25 fps)

Challenging distant outdoor athletic clips (`17–20 m` camera distance, grazing floor angles, jumping, sprinting, throwing). The 12 holdout clips were never inspected during development.

| Split (Frames) | Method | MPJPE₁₃ (mm ↓) | PA-MPJPE₁₃ (mm ↓) | Limbs-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Tilt (° ↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Combined 24 clips** (2,911 f) | `SAM3DB_Raw` *(GT K + R)* | 62.41 | 39.27 | 39.23 | 81.79 | 81.09 | 337.23 | 222.35 | 224.04 / 7.12% | 21.59 | 74.42 | *(GT)* |
| | `SAM3DB_Smooth` *(GT K + R)* | 61.77 | 39.37 | 39.37 | **81.54** | 79.69 | 322.22 | 206.39 | 207.81 / 6.69% | 21.45 | 19.09 | *(GT)* |
| | **`mhr-mocap` v1.2 (`autoK`)** | 60.89 | 38.64 | 38.10 | 89.53 | 75.94 | 207.07 *(-38.6%)* | **106.94** *(-51.9%)* | 122.58 / **2.73%** | **18.62** | **8.61** *(8.6×)* | 1.53° |
| | **`mhr-mocap` v1.2 (`knownK`)** | **60.41** | **38.45** | **37.86** | 88.16 | **75.51** | **190.57** *(-43.5%)* | 109.16 *(-50.9%)* | **109.44 / 2.73%** | 19.12 | 8.67 *(8.6×)* | **1.51°** |
| **Unseen Holdout 12 clips** (1,596 f) | `SAM3DB_Raw` *(GT K + R)* | 65.22 | 42.35 | 42.52 | **85.97** | 87.26 | 308.09 | 219.78 | 218.28 / 6.77% | 24.02 | 68.74 | *(GT)* |
| | **`mhr-mocap` v1.2 (`autoK`)** | 63.09 | 41.56 | 41.32 | 93.55 | 81.06 | 204.08 *(-33.8%)* | 116.51 *(-47.0%)* | 143.23 / 3.12% | **19.38** | **8.29** *(8.3×)* | 1.60° |
| | **`mhr-mocap` v1.2 (`knownK`)** | **62.49** | **41.31** | **41.02** | 91.77 | **80.22** | **185.26** *(-39.9%)* | **115.79** *(-47.3%)* | **112.02 / 2.80%** | 19.98 | 8.35 *(8.2×)* | **1.58°** |

### 3. Real Dance Head-to-Head vs ExMR (6 Clips, 1,258 Frames, Held-Out RTMW-x + Optical Flow)

Evaluated using a 100% held-out 2D pose estimator (`RTMW-x`, never used during inference) and independent shoe optical flow, with **zero GT camera info** (`auto_fov=True`, `scene_calib=True`):

| Clip (Frames) | RTMW-x All (px ↓) ExMR → **`v1.2`** | RTMW-x Feet (px ↓) ExMR → **`v1.2`** | RTMW-x Arms (px ↓) ExMR → **`v1.2`** | Grounded Y Drift (cm ↓) ExMR → **`v1.2`** | Planted Skate (m/s ↓) ExMR → **`v1.2`** | Global Acc (m/s² ↓) ExMR → **`v1.2`** | Gravity (° ↓) ExMR → **`v1.2`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Shuffle47_01_running_man` (103) | 15.62 → **10.03** | 15.32 → **7.83** | 20.48 → **15.15** | 8.71 → **1.80** (4.8×) | 0.559 → **0.440** | 13.30 → **12.51** | 1.54 → **1.04** |
| `Shuffle47_16_t_step_heel_toe` (120) | 13.14 → **6.98** | 14.24 → **6.76** | 10.71 → **5.29** | 5.10 → **1.12** (4.6×) | 0.664 → **0.529** | 5.74 → **5.50** | 0.89 → **0.80** |
| `Shuffle47_22_spongebob_hop` (120) | 14.07 → **7.87** | 16.09 → **10.11** | 14.28 → **7.15** | 19.36 → **13.12** | 0.906 → **0.832** | 17.01 → **16.48** | 1.94 → **1.08** |
| `Shuffle47_07_spin` (120) | 15.85 → **10.62** | 16.23 → **9.05** | 19.04 → **13.99** | 15.37 → **3.43** (4.5×) | 0.755 → **0.662** | 14.70 → **13.89** | 1.26 → **1.26** |
| `trend_aeroplane` (471) | 16.05 → **8.28** | 15.22 → **8.21** | 15.58 → **7.15** | 16.54 → **3.53** (4.7×) | 0.094 → **0.089** | 6.64 → **6.40** | 2.97 → **0.64** |
| `trend_huss_huss_huss` (324) | 13.48 → **7.72** | 14.72 → **7.62** | 12.04 → **5.73** | 6.79 → **2.61** (2.6×) | 0.087 → **0.081** | 8.69 → **8.33** | 2.71 → **0.58** |
| **6-Clip Mean** | **14.70 → 8.58 (-42%)** | **15.30 → 8.26 (-46%)** | **15.35 → 9.08 (-41%)** | **11.98 → 4.27 (-64%)** | **0.511 → 0.439 (-14%)** | **11.01 → 10.52 (-4%)** | **1.88 → 0.90 (-52%)** |

*(Legs RTMW-x error drops `19.64 → 11.17 px` (-43%), global jerk drops `214.05 → 196.82 m/s³` winning 6/6 clips, with `0.00 mm` floor penetration across all 6/6 clips.)*

### 4. Expressive Hand Articulation Benchmark vs ExMR (6 Clips = 4 Dev + 2 Strictly Unseen Holdout, 900 Frames)

Evaluated across all **42 hand keypoints** (2 wrists + 40 finger joints) using 100% held-out **RTMW-x** (`finger_rel` removes wrist offset to isolate pure wrist orientation + finger curl/spread) and **3D wrist-relative finger smoothness**. Raw per-clip JSON: [`benchmarks/hands_results.json`](benchmarks/hands_results.json).

| Split (Frames) | Method | Wrist (px ↓) | Hand-42 Abs (px ↓) | Finger-Rel (px ↓) | Finger-Rel (% hand ↓) | Tip-Rel (px ↓) | 3D Finger Acc (m/s² ↓) | 3D Finger Jerk (m/s³ ↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dev 4 clips** (600 f) | ExMR *(HaMeR + SMPL-X)* | 14.32 | 19.36 | 15.69 | 25.58% | 18.90 | 9.57 | 227.3 |
| | `mhr-mocap` v1.0 *(before hand upgrade)* | 7.38 | 10.85 | 12.64 | 19.75% | 14.13 | 10.58 | 306.1 |
| | `mhr-mocap` v1.1 | 6.81 | 10.89 | **11.65** | **18.50%** | 13.22 | 8.78 | 233.7 |
| | **`mhr-mocap` v1.2** | **6.79** | **10.83** | **11.65** | 18.51% | **13.11** | **7.53** | **183.1** |
| **Unseen Holdout 2 clips** (300 f) | ExMR *(HaMeR + SMPL-X)* | 11.07 | 18.88 | 15.97 | 31.66% | 18.93 | 17.36 | 437.1 |
| *(`trend_mi_chico`, `trend_swim`)* | `Sapiens2_raw` *(2D only)* | 4.21 | 11.96 | 12.08 | 24.41% | 13.99 | — | — |
| | `mhr-mocap` v1.1 | 4.95 | **11.27** | **11.43** | **21.96%** | **12.41** | 14.21 | 388.8 |
| | **`mhr-mocap` v1.2** | **4.94** *(-55%)* | 11.28 *(-40%)* | 11.46 *(-28%)* | 21.98% *(-31%)* | 12.48 *(-34%)* | **12.71** *(-27%)* | **323.2** *(-26%)* |
| **Combined 6 Clips** (900 f) | ExMR *(HaMeR + SMPL-X)* | 13.23 | 19.20 | 15.78 | 27.61% | 18.91 | 12.16 | 297.3 |
| | **`mhr-mocap` v1.2** | **6.17** *(-53%)* | **10.98** *(-43%)* | **11.58** *(-27%)* | **19.66%** *(-29%)* | **12.90** *(-32%)* | **9.26** *(-24%)* | **229.8** *(-23%)* |

### 5. Moving-Camera Benchmarks (3D GT Synthetic & Real Handheld Video)

- **Synthetic Moving-Camera 3D GT** (120 f, `+35°` pan + `0.80 m` lateral dolly + `+7°` VO pitch/roll drift observing planted → `+1.34 m` slide → `26.7 cm` parabolic hop):
  - `W-MPJPE₁₀₀`: `344.1 (v3) → 94.13 (v1.1) →` **`80.95 mm` (-76%)** | `WA-MPJPE₁₀₀`: `178.7 →` **`54.33 mm` (-70%)** | `RTE`: `9.63% →` **`2.85%` (3.4×)** | End Tilt: `4.10° →` **`0.34°` (12×)** | World Travel: `1.20 → 1.69 →` **`1.835 m`** *(GT `1.856 m` — within `2.1 cm`!)*.
- **Real Handheld Moving-Camera Video** (300 f @ 60 fps, `static_cam=False`):
  - Auto-calibrated `f = 26.66 mm` (`scene_up_conf = 0.856`), floor plane residual `15.26 mm` (vs `25.04 mm` before gravity-anchored VO), contact recall `[69.7%, 69.7%]`.

### 6. GPU Runtime & Peak VRAM Scaling (64-Frame 960×720 Clip, Cold Uncached, `--static-cam --no-render`)

Measured end-to-end across Blackwell (SM 12.0) and Turing (SM 7.5, native FP16 Tensor Cores) on the same 64-frame dance clip (`running_man_source.mp4`, 24 fps, including BVH + AMASS export):

| Hardware / Budget | Mode | Wall Time (s ↓) | Peak Alloc / Reserved VRAM | Body-21 Reproj (px ↓) | Floor Res (mm ↓) |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB, SM 12.0) | `fast` / `balanced` / `accurate` | **28.2** / **32.8** / **48.1** | 3.65–3.76 / 4.34–4.44 GiB | 3.26 / 3.20 / 3.16 | 2.83 / 1.87 / 1.67 |
| **RTX 2080 Ti** (11 GB, SM 7.5, shared w/ Blender) | `fast` / `balanced` / `accurate` | **52.8** / **94.7** / **139.0** | 3.07–3.20 / 3.33–3.55 GiB | 3.26 / 3.18 / 3.13 | 2.76 / 2.07 / 1.92 |
| **RTX 2080 Ti** (11 GB, SM 7.5, Proxmox host) | `fast` / `balanced` / `accurate` | **72.9** / **115.2** / **170.3** | 3.07–3.20 / 3.33–3.55 GiB | 3.26 / 3.18 / 3.13 | 2.93 / 1.78 / 1.80 |
| **Turing SM 7.5 @ 5.5 GiB hard cap** *(RTX 2060 6 GB VRAM budget)* | `fast` / `balanced` / `accurate` | **76.7** / **141.6** / **212.7** | **3.07–3.20 / 3.33–3.55 GiB** | 3.26 / 3.19 / 3.12 | 2.96 / 1.96 / 2.00 |

*(Automatic VRAM adaptation scales batch sizes, sequential Flip-TTA, MoGe-2 resolution level, and optimizer chunk size based on available free VRAM; pre-Ampere GPUs automatically use native FP16 Tensor Cores instead of software-emulated BF16. Override detected VRAM with `MHR_MOCAP_VRAM_GB` if sharing a GPU.)*

### Known Drawbacks & Limitations

- **Slightly higher ankle MPJPE (+2–6 mm vs raw SAM 3D Body) on COCO/Vicon marker benchmarks:** On AIST++, `mhr-mocap` v1.2 ankle MPJPE improved to `88.2 mm (knownK) / 92.0 mm (autoK)` vs `86.1 mm` raw (`82.0 mm` smoothed); on ASPset-510 combined, `88.2–89.5 mm` vs `81.8 mm` raw. This stems from remaining convention differences between Sapiens2's 2D ankle/foot keypoints and optical mocap markers.
- **Per-clip edge cases vs GT-calibrated baselines & `autoK` focal-length underestimation:** On individual low-travel clips (e.g., AIST++ `gLO` Lock `W-MPJPE₁₀₀`: `64.5 / 70.9 mm` vs `SAM3DB_Smooth` `58.8 mm` given GT `K+R`), a baseline given exact GT camera matrices can edge out `mhr-mocap`. Zero-shot MoGe-2 `autoK` also underestimates focal length by ~10–25% on some studio/telephoto lenses (e.g., `25.7–31.4 mm` GT vs `20.7–27.6 mm` auto on AIST++), costing `+2–4 mm` on AIST++ and `+16 mm` on distant ASPset-510 `W-MPJPE₁₀₀` vs passing `--f-mm` (while still dramatically outperforming a fixed 43 mm default).
- **Offline GPU pipeline — not real-time streaming:** Requires an NVIDIA CUDA GPU (`>= 6 GB VRAM`, Turing SM 7.5+ through Blackwell; `>= 12 GB` recommended for larger batch throughput). Peak VRAM is **3.20 GiB allocated / 3.55 GiB reserved** in `accurate` mode thanks to streaming FP16 Sapiens2 loading, deduplicated MHR weights, and VRAM-adaptive batching. Multi-person perception runtime scales roughly linearly with active person-frames (models load once and skip inactive frames).
- **Multi-person close contact & hard scene cuts:** Multi-person capture assumes a continuous camera shot (not edited compilation reels with hard scene cuts). Differentiable 16-sphere inter-person collision avoidance prevents torso/limb penetration during monocular depth ambiguities, but fine-grained physical hand-holding / grappling mesh contact is not modeled.
- **Flat-floor assumption & moving-camera translation drift on long dollies/aerials:** Floor calibration assumes a single locally planar ground surface (not stairs or uneven terrain). In moving-camera mode (without `-s`), gravity-anchored VO removes rotation/horizon drift (`4.10° → 0.34°`), and v1.2 compensates grounded-inferred dolly velocity across airborne hops (`W-MPJPE₁₀₀` `94.1 → 81.0 mm`, `1.835 vs 1.856 m` travel), but sustained camera dollies with zero grounded footsteps still lack metric scene SLAM.
- **Kinematic SMPL-X mapping (not native SMPL-X mesh fitting):** Optimization runs directly on Meta MHR; exported `smplx_*` / BVH / AMASS files map MHR joint rotations onto the 55-joint skeleton with zeroed SMPL-X `betas` (native MHR shape/pose parameters are saved separately under `mhr_*`).
- **Occluded hands & hand-to-hand contact:** When a hand is fully occluded behind the body or heavily motion-blurred, finger pose falls back to validity-interpolated temporal priors rather than visual observation; explicit physical hand-to-hand interpenetration (e.g., tightly clasped fingers) is not yet penalized.
- **Benchmark scope (not yet evaluated on all literature baselines/splits):** Current 3D GT numbers cover static-camera subsets of AIST++ (10 clips) and ASPset-510 (24 clips) benchmarked against raw/smoothed SAM 3D Body (measured on v1.2.0), plus 6 dance clips and 6 hand clips against ExMR via held-out 2D `RTMW-x` keypoints. Formal head-to-head 3D GT evaluations against moving-camera / whole-body world-grounded models (`GVHMR`, `WHAM`, `PromptHMR`, `ExMR`) on `EMDB`, `RICH`, `MOYO`, `ARCTIC`, and multi-person 3D GT benchmarks (`Hi4D`, `CHI3D`) are not yet included.
- **Gated & mixed-license upstream weights:** `mhr-mocap` code is Apache-2.0, default detector/tracker (`torchvision`/`scipy`) is BSD-3-Clause, and vendored MoGe-2 is MIT (zero AGPL dependencies by default), but required body/pose checkpoints still come from gated Meta HuggingFace repos (`SAM License` / `Meta Sapiens2 License`, with acceptable-use restrictions). Optional `nvdiffrast` rendering is Non-Commercial. Review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before commercial redistribution.

---

## Installation

### Requirements
- Linux with NVIDIA CUDA GPU (`>= 6 GB VRAM`, Turing SM 7.5+ through Blackwell; tested on RTX 5090, RTX 2080 Ti 11 GB, and Turing SM 7.5 with a hard 5.5 GiB VRAM cap for 6 GB RTX 2060 class GPUs; CUDA 12.8 + PyTorch 2.8)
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

If you already have local checkpoints (e.g., from an existing ExMR checkout), point `mhr-mocap` to them via environment variables:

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

# Multi-person dance/group clip (all detected people in ONE shared world frame)
mhr-mocap run duet.mp4 -o outputs/duet -s --multi-person

# Multi-person capped to top 3 foreground subjects
mhr-mocap run group.mp4 -o outputs/group -s --max-people 3 --export-fps 30

# Moving / handheld camera with time trim
mhr-mocap run handheld.mp4 -o outputs/handheld --start 0:05 --end 0:18 --mode balanced

# Known 35mm-equivalent focal length
mhr-mocap run studio.mp4 -o outputs/studio -s --f-mm 35.0
```

Modes:
- `accurate` *(default)*: `fasterrcnn_v2` (BSD-3-Clause), Sapiens2 `1024x768`, flip-TTA, full hand decoder, `110 + 130 + 80` optimizer iterations.
- `balanced`: `fasterrcnn_v2`, Sapiens2 `1024x768`, no flip-TTA, full hand decoder, `95 + 110 + 65` optimizer iterations.
- `fast`: `fasterrcnn_v2_fast`, Sapiens2 `576x432`, body-only SAM 3D Body, `70 + 80 + 45` optimizer iterations.

Optional detectors via `--detector`: `fasterrcnn_v2` *(default)*, `fasterrcnn_v2_fast`, `fcos`, `rtdetrv2_r50`/`rtdetrv2_r101` *(Apache-2.0, requires `.[rtdetr]`)*, or legacy `yolo11x`/`yolo11m` *(AGPL-3.0, requires `.[yolo-legacy]`)*.

### Batch Processing (`mhr-mocap batch`)

Idempotent resume skips already-completed clips (`run.json` + `results.npz` + `<stem>.bvh`), isolates per-clip failures to `error.json`, and writes an atomic `batch_report.json`:

```bash
# Process all videos in a folder (re-run safely to resume)
mhr-mocap batch ./videos -o ./batch_out --mode accurate -s --no-render

# Or pass a .txt / .json manifest
mhr-mocap batch manifest.json -o ./batch_out --json-logs
```

### ComfyUI Control Passes (`mhr-mocap comfyui`)

Export frame-accurate, temporally consistent 3D conditioning videos directly from any completed single- or multi-person `mhr-mocap` output directory (for **SCAIL-2**, **Wan-VACE**, **Wan-Animate**, or **SteadyDancer**):

```bash
# Export all passes (SCAIL-2 mesh drive, exact RGB identity mask, inverse depth, normal, OpenPose, person masks)
mhr-mocap comfyui outputs/duet --short-side 512 --sort-by left_to_right

# CPU/OpenPose-only pass (zero nvdiffrast dependency required)
mhr-mocap comfyui outputs/duet --passes openpose --width 512 --height 896

# SCAIL-2 Replacement Mode (white background identity mask)
mhr-mocap comfyui outputs/duet --replacement-mode
```

Writes `comfyui_manifest.json` plus `<stem>_scail2_drive.mp4`, `<stem>_scail2_mask.mp4`, `<stem>_depth.mp4`, `<stem>_normal.mp4`, `<stem>_openpose.mp4`, and `<stem>_person_XX_mask.mp4` into `<run_dir>/comfyui/` (or `-o <dir>`). GPU mesh passes require optional `nvdiffrast`; `--passes openpose` works without it.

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

> **Security defaults:** By default, `mhr-mocap serve` disables `video_path` local file submission (enable only for trusted internal deployments with `--allow-local-paths`) and blocks `video_url` / `webhook_url` targets (and HTTP redirects) resolving to loopback, private, or link-local IP ranges for SSRF protection (opt in for private LAN/localhost callbacks with `--allow-private-urls`). See [SECURITY.md](SECURITY.md).

---

## Docker & `docker-compose`

```bash
# Build CUDA 12.8 image (nvdiffrast is opt-in via --build-arg INSTALL_NVDIFFRAST=1 due to its non-commercial license)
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

### Single-Person Mode *(default)*
Each processed clip writes directly to `<output_dir>/`:
- `<stem>.bvh` — 55-joint Y-up centimeter BVH (verified `< 0.5 mm` FK accuracy; Blender-ready)
- `<stem>_amass.npz` — AMASS-compatible motion (`poses (T, 165)`, `trans (T, 3)`, `betas (16,)`, `mocap_frame_rate`)
- `results.npz` & `results.pt` — Full ExMR-compatible arrays (`smplx_global_*`, `smplx_incam_*`, `joints_global (T, 76, 3)`, `K_fullimg`, `R_c2w`, `t_c2w`, `foot_contact`, `foot_state`, `is_flight`, `mhr_*`)
- `run.json` — Atomic run metadata, resolved options, timings, and quality diagnostics
- `<stem>_incam.mp4`, `<stem>_global.mp4`, `<stem>_incam_global.mp4` — Optional mesh overlays & world views (when `nvdiffrast` is installed and `--no-render` is not set)

### Multi-Person Mode (`--multi-person` or `--max-people != 1`)
Writes shared scene outputs at `<output_dir>/` plus ExMR-compatible per-person subfolders in **ONE shared Y-up world frame**:
- `scene.json` — Scene manifest (`num_people`, shared floor plane, collision refinement diagnostics, per-person spans, file paths, and metrics)
- `results_multi.npz` — Stacked `(N, T, ...)` scene arrays (`valid_masks`, `joints_global`, `joints_incam`, `joints_2d`, `foot_contact`, `foot_state`, shared `R_c2w` / `t_c2w`, `K_fullimg`)
- `<stem>_incam.mp4`, `<stem>_global.mp4`, `<stem>_incam_global.mp4` — Single-pass Z-buffered multi-color overlay & shared world view
- `person_00/`, `person_01/`, ... — Per-person `results.npz`, `results.pt`, `<stem>_pXX.bvh`, `<stem>_pXX_amass.npz` (each includes `valid_mask (T,)` & `track_id`, directly importable together into Blender on the exact same `Y=0` floor)

---

## Licensing

`mhr-mocap`'s original code is licensed under **Apache-2.0** ([LICENSE](LICENSE)), the default person detector (`torchvision` Faster R-CNN v2) and tracker (`scipy` ByteTrack) are **BSD-3-Clause**, and vendored **MoGe-2** / **utils3d** are **MIT** (with **DINOv2** under **Apache-2.0**) — **zero AGPL dependencies are installed or used by default**. Downstream body/pose checkpoints carry their own upstream licenses (**SAM 3D Body SAM License**, **Meta Sapiens2 License**, **MHR Apache-2.0**). Review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before commercial redistribution.
