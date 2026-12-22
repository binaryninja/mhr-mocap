# `mhr-mocap`

**World-grounded differentiable 3D human body, foot, and hand motion capture on Meta MHR — with zero SMPL-X or MANO registration files required.**

`mhr-mocap` is a standalone, GPU-accelerated production pipeline and drop-in ExMR replacement. It combines **YOLO11 + ByteTrack**, **MoGe-2** automatic camera FOV & floor-normal calibration, **Sapiens2-1B** (all 70 whole-body + foot + finger keypoints with Flip-TTA), **SAM 3D Body** (body + dedicated left/right hand decoders with Flip-TTA-anchored hand boxes and scale fusion), **gravity-anchored visual odometry**, and a **3-stage differentiable PyTorch MHR bundle adjuster** (kinematics → floor/ballistic physics → dedicated Stage-C wrist & 54-DOF finger polish).

<p align="center">
  <img src="docs/assets/running_man_exmr_vs_mhr_mocap.gif" alt="ExMR vs mhr-mocap — Running Man animated comparison" width="800" />
</p>

---

## Benefits & Drawbacks Up Front

### Measured Benefits

- **Dramatically tighter world grounding & trajectories (even with ZERO camera calibration):**
  - On **AIST++ `pose_test`** (10 dance genres, 2,635 real 3D GT frames), `mhr-mocap` with **auto-calibrated FOV & floor (`autoK`, zero GT camera info)** cuts `W-MPJPE₁₀₀` by **-29.8%** (`123.2 → 86.4 mm`, vs raw SAM 3D Body *given GT intrinsics + GT camera rotation*), cuts `RTE` by **-35.5%** (`2.40% → 1.49%`), reduces world acceleration jitter **5.7×** (`31.4 → 5.49 m/s²`), and achieves sub-degree **`0.97°`** world gravity tilt (`0.92°` with known `K`).
  - On **ASPset-510 `test`** (24 distant outdoor Vicon sports clips = 12 dev + 12 strictly unseen holdout, 2,911 frames), `mhr-mocap` cuts `W-MPJPE₁₀₀` by **-36.4% (`autoK`) / -40.3% (`knownK`)**, cuts `WA-MPJPE₁₀₀` in half (**-50.3%**, `222.4 → 110.6 mm`), cuts `RTE` **2.5×** (`7.12% → 2.89%`), and slashes world acceleration error **8.7×** (`74.4 → 8.58 m/s²`) — generalizing identically on the 12 unseen holdout clips.
- **Large real-video gains over ExMR across BOTH body/feet (6/6 clips) AND articulated hands (6/6 expressive clips, 900 f incl. 2 unseen holdout):**
  - **Body & Feet** (held-out RTMW-x + optical flow across 1,258 dance frames): **-41%** all-joint error (`14.68 → 8.59 px`), **-46%** foot error (`15.27 → 8.23 px`), **-48%** leg error (`19.64 → 10.14 px`), **-64%** grounded vertical drift (`11.98 → 4.32 cm`), **-17%** planted foot skate (`0.518 → 0.430 m/s`, winning 6/6 clips), **2.4×** tighter gravity (`1.88° → 0.77°`), and **`0.00 mm`** floor penetration.
  - **Hands & Fingers** (6 expressive dance clips = 4 dev + 2 strictly unseen holdout, 900 frames, held-out RTMW-x 42-hand keypoints): beats ExMR on **all 7/7 metrics** — **-53%** wrist error (`13.23 → 6.19 px`), **-43%** 42-joint hand error (`19.20 → 11.02 px`), **-27%** wrist-relative finger error (`15.78 → 11.58 px`), **-32%** fingertip error (`18.91 → 12.95 px`), and **smoother 3D fingers** (`12.16 → 10.59 m/s²` accel, `297.3 → 285.4 m/s³` jerk), while outperforming even raw 2D Sapiens2-1B on all finger metrics.
- **Preserves sliding shuffles & airborne hops:** 3-state physical sole contact (`airborne` / `planted` / `sliding`) distinguishes moonwalks/slides from planted stances and enforces Newton's 1st & 2nd Laws during flight.
- **100% local, zero SMPL-X/MANO registration, production-ready:** No 20 s hosted upload limits; exports drop-in ExMR `results.npz` / `results.pt`, 55-joint BVH (`< 0.5 mm` FK error, Blender-ready), AMASS `.npz`, resumable batch CLI, Docker image, and a FastAPI async job server with SQLite persistence and HMAC-SHA256 webhooks.

### Known Drawbacks & Limitations

- **Slightly higher ankle MPJPE (+4–8 mm vs raw SAM 3D Body) on COCO/Vicon marker benchmarks:** On AIST++, `mhr-mocap` ankle MPJPE is `90.6 mm (knownK) / 94.1 mm (autoK)` vs `86.1 mm` raw (`82.0 mm` smoothed); on ASPset-510, `84.6–92.6 mm` vs `76.7–86.0 mm` raw. This stems from Sapiens2's hip/ankle 2D keypoint convention differing slightly from optical mocap markers (plus Stage-A leg scale adaptation), and on ASPset-510 `PA-MPJPE₁₃` MHR's skeleton `c_neck` sits `29.6 mm` below MHR-70's surface neck keypoint (`Limbs-12 PA-MPJPE` beats both raw and smoothed SAM 3D Body).
- **Per-clip edge cases vs GT-calibrated baselines & `autoK` focal-length underestimation:** On individual low-travel or inverted floorwork clips (e.g., AIST++ `gLO` Lock `W-MPJPE₁₀₀`: `66.0 / 70.4 mm` vs `SAM3DB_Smooth` `58.8 mm` with GT `K+R`; `gPO` Pop & `gBR` Break local MPJPE), a baseline given exact GT camera matrices can edge out `mhr-mocap`. Zero-shot MoGe-2 `autoK` also underestimates focal length by ~10–25% on some wide studio lenses (e.g., `25.7–31.4 mm` GT vs `20.7–27.6 mm` auto on AIST++), costing `+2–4 mm` vs passing `--f-mm` (while still vastly outperforming a fixed 43 mm default).
- **Offline GPU pipeline — not real-time streaming:** Requires an NVIDIA CUDA GPU (`>= 12 GB VRAM` recommended). On an RTX 5090, a cold uncached run takes `~32–47 s` for a 30–45 frame clip (including ~15–20 s model loading + perception + optimization); 2-stage optimization alone takes `~15–28 s` per 100–300 frame clip.
- **Single-person capture only:** YOLO11 + ByteTrack selects and reconstructs one primary subject per video; simultaneous multi-person capture is not supported.
- **Flat-floor assumption & moving-camera translation drift on long dollies/aerials:** Floor calibration assumes a single locally planar ground surface (not stairs or uneven terrain). In moving-camera mode (without `-s`), gravity-anchored VO removes rotation/horizon drift (`4.10° → 0.32°`), but world translation relies on foot contacts, shoe optical flow, and ballistic flight rather than metric scene SLAM — so sustained camera dollies without grounded footsteps still accumulate translation error (in our synthetic 120-frame dolly+pan+hop test, `1.69 m` vs `1.86 m` GT travel, `94.1 mm` `W-MPJPE₁₀₀`).
- **Kinematic SMPL-X mapping (not native SMPL-X mesh fitting):** Optimization runs directly on Meta MHR; exported `smplx_*` / BVH / AMASS files map MHR joint rotations onto the 55-joint skeleton with zeroed SMPL-X `betas` (native MHR shape/pose parameters are saved separately under `mhr_*`).
- **Occluded hands & hand-to-hand contact:** When a hand is fully occluded behind the body or heavily motion-blurred, finger pose falls back to validity-interpolated temporal priors rather than visual observation; explicit physical hand-to-hand interpenetration (e.g., tightly clasped fingers) is not yet penalized.
- **Gated & mixed-license upstream weights:** `mhr-mocap` code is Apache-2.0 and vendored MoGe-2 is MIT, but required checkpoints come from gated Meta HuggingFace repos (`SAM` / `Sapiens` licenses) and Ultralytics `YOLO11` is **AGPL-3.0**. Review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before commercial redistribution.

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

Evaluated across **5,546 real 3D ground-truth frames** (AIST++ & ASPset-510, including **12 strictly unseen holdout clips**), **6 real dance clips head-to-head vs ExMR** (held-out RTMW-x + optical flow), and **moving-camera 3D GT & handheld video**. Full per-genre tables, solver progression (`v1 → v5`), and metric definitions are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), with raw JSONs in [`benchmarks/`](benchmarks/).

### 1. AIST++ `pose_test` — All 10 Dance Genres (2,635 Real Multi-View 3D GT Frames @ 30 fps)

*Fairness note:* `SAM3DB_Raw` and `SAM3DB_Smooth` were given **exact ground-truth intrinsics `K` AND ground-truth camera rotation `R_w2c`** for world metrics; `mhr-mocap (autoK)` receives **zero** GT camera info.

| Method | MPJPE₁₇ (mm ↓) | PA-MPJPE₁₇ (mm ↓) | Body-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | Local ACC (m/s² ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Floor Tilt (° ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + GT R)* | 79.34 | 33.94 | 40.15 | 86.06 | 93.65 | 17.29 | 123.19 | 84.72 | 66.63 / 2.40% | 14.14 | 31.41 | *(GT)* |
| `SAM3DB_Smooth` *(GT K + GT R)* | 77.73 | 32.83 | 38.74 | **82.04** | 90.46 | 6.79 | 113.86 | 80.05 | 62.68 / 2.26% | 12.63 | 9.41 | *(GT)* |
| **`mhr-mocap` (`autoK`, ZERO GT K)** | 78.06 | 32.42 | 37.48 | 94.14 | 90.83 | 6.11 | 86.42 *(-29.8%)* | 69.05 | **42.96 / 1.49%** | **9.46** | 5.49 *(5.7×)* | 0.97° |
| **`mhr-mocap` (`knownK`)** | **75.85** | **32.11** | **37.00** | 90.57 | **87.03** | **6.10** | **84.29** *(-31.6%)* | **68.18** | 48.71 / 1.65% | 9.63 | **5.48** *(5.7×)* | **0.92°** |

### 2. ASPset-510 `test` — 24 Outdoor Vicon Clips Including 12 Strictly Unseen Holdout Clips (2,911 Frames @ 25 fps)

Challenging distant outdoor athletic clips (`17–20 m` camera distance, grazing floor angles, jumping, sprinting, throwing). The 12 holdout clips were never inspected during development.

| Split (Frames) | Method | MPJPE₁₃ (mm ↓) | Limbs-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Tilt (° ↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Combined 24 clips** (2,911 f) | `SAM3DB_Raw` *(GT K + R)* | 62.41 | 39.24 | 81.79 | 81.09 | 337.22 | 222.35 | 224.03 / 7.12% | 21.59 | 74.41 | *(GT)* |
| | `SAM3DB_Smooth` *(GT K + R)* | 61.78 | 39.39 | **81.54** | 79.69 | 322.20 | 206.39 | 207.79 / 6.69% | 21.45 | 19.09 | *(GT)* |
| | **`mhr-mocap` (`autoK`)** | 61.23 | 39.08 | 89.13 | 74.49 | 214.40 *(-36.4%)* | **110.56** *(-50.3%)* | 125.13 / **2.89%** | **18.61** | **8.58** *(8.7×)* | 1.97° |
| | **`mhr-mocap` (`knownK`)** | **60.73** | **38.91** | 88.03 | **73.91** | **201.46** *(-40.3%)* | 115.21 *(-48.2%)* | **115.28** / 3.05% | 19.47 | 8.65 *(8.6×)* | **1.91°** |
| **Unseen Holdout 12 clips** (1,596 f) | `SAM3DB_Raw` *(GT K + R)* | 65.22 | 42.54 | **85.97** | 87.26 | 308.14 | 219.79 | 218.28 / 6.77% | 24.02 | 68.74 | *(GT)* |
| | **`mhr-mocap` (`autoK`)** | 62.86 | 42.22 | 92.55 | 78.98 | 210.23 *(-31.8%)* | 119.81 *(-45.5%)* | 145.07 / 3.21% | **19.23** | **8.27** *(8.3×)* | 2.00° |
| | **`mhr-mocap` (`knownK`)** | **62.32** | **41.99** | 90.85 | **78.21** | **193.49** *(-37.2%)* | **119.26** *(-45.7%)* | **114.36 / 2.90%** | 19.89 | 8.36 *(8.2×)* | **1.96°** |

### 3. Real Dance Head-to-Head vs ExMR (6 Clips, 1,258 Frames, Held-Out RTMW-x + Optical Flow)

Evaluated using a 100% held-out 2D pose estimator (`RTMW-x`, never used during inference) and independent shoe optical flow, with **zero GT camera info** (`auto_fov=True`, `scene_calib=True`):

| Clip (Frames) | RTMW-x All (px ↓) ExMR → **`mhr-mocap`** | RTMW-x Feet (px ↓) ExMR → **`mhr-mocap`** | RTMW-x Legs (px ↓) ExMR → **`mhr-mocap`** | Grounded Y Drift (cm ↓) ExMR → **`mhr-mocap`** | Planted Skate (m/s ↓) ExMR → **`mhr-mocap`** | Gravity Spread (° ↓) ExMR → **`mhr-mocap`** |
|---|---:|---:|---:|---:|---:|---:|
| `Shuffle47_01_running_man` (103) | 15.55 → **10.07** (-35%) | 15.27 → **7.81** (-49%) | 18.28 → **11.17** (-39%) | 8.71 → **1.98** (4.4×) | 0.559 → **0.417** (-25%) | 1.54 → **0.89** |
| `Shuffle47_16_t_step_heel_toe` (120) | 13.14 → **6.82** (-48%) | 14.25 → **6.71** (-53%) | 18.95 → **7.74** (-59%) | 5.10 → **1.14** (4.5×) | 0.655 → **0.510** (-22%) | 0.89 → **0.71** |
| `Shuffle47_22_spongebob_hop` (120) | 14.13 → **7.84** (-45%) | 16.22 → **10.11** (-38%) | 19.41 → **9.27** (-52%) | 19.36 → **13.09** (-32%) | 0.909 → **0.846** (-7%) | 1.94 → **0.88** |
| `Shuffle47_07_spin` (120) | 15.75 → **10.70** (-32%) | 16.13 → **9.04** (-44%) | 19.14 → **12.12** (-37%) | 15.37 → **3.56** (4.3×) | 0.805 → **0.642** (-20%) | 1.26 → **1.05** |
| `trend_aeroplane` (471) | 16.08 → **8.28** (-49%) | 15.22 → **8.22** (-46%) | 22.17 → **10.15** (-54%) | 16.54 → **3.59** (4.6×) | 0.098 → **0.092** (-6%) | 2.97 → **0.58** |
| `trend_huss_huss_huss` (324) | 13.44 → **7.83** (-42%) | 14.56 → **7.51** (-48%) | 19.91 → **10.39** (-48%) | 6.79 → **2.58** (2.6×) | 0.079 → **0.074** (-6%) | 2.71 → **0.52** |
| **6-Clip Mean** | **14.68 → 8.59 (-41%)** | **15.27 → 8.23 (-46%)** | **19.64 → 10.14 (-48%)** | **11.98 → 4.32 (-64%)** | **0.518 → 0.430 (-17%)** | **1.88 → 0.77 (-59%)** |

*(Arms RTMW-x error also drops `15.30 → 10.72 px` (-30%), with `0.00 mm` floor penetration across all 6/6 clips.)*

### 4. Expressive Hand Articulation Benchmark vs ExMR (6 Clips = 4 Dev + 2 Strictly Unseen Holdout, 900 Frames)

Evaluated across all **42 hand keypoints** (2 wrists + 40 finger joints) using 100% held-out **RTMW-x** (`finger_rel` removes wrist offset to isolate pure wrist orientation + finger curl/spread) and **3D wrist-relative finger smoothness**. Raw per-clip JSON: [`benchmarks/hands_results.json`](benchmarks/hands_results.json).

| Split (Frames) | Method | Wrist (px ↓) | Hand-42 Abs (px ↓) | Finger-Rel (px ↓) | Finger-Rel (% hand ↓) | Tip-Rel (px ↓) | 3D Finger Acc (m/s² ↓) | 3D Finger Jerk (m/s³ ↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dev 4 clips** (600 f) | ExMR *(HaMeR + SMPL-X)* | 14.32 | 19.36 | 15.69 | 25.58% | 18.90 | 9.57 | **227.3** |
| | `mhr-mocap` v1.0 *(before hand upgrade)* | 7.38 | 10.85 | 12.64 | 19.75% | 14.13 | 10.58 | 306.1 |
| | **`mhr-mocap` v1.1** | **6.81** | **10.89** | **11.65** | **18.50%** | **13.22** | **8.78** | 233.7 |
| **Unseen Holdout 2 clips** (300 f) | ExMR *(HaMeR + SMPL-X)* | 11.07 | 18.88 | 15.97 | 31.66% | 18.93 | 17.36 | 437.1 |
| *(`trend_mi_chico`, `trend_swim`)* | `Sapiens2_raw` *(2D only)* | 4.23 | 12.00 | 12.18 | 24.62% | 14.25 | — | — |
| | **`mhr-mocap` v1.1** | **4.95** *(-55%)* | **11.27** *(-40%)* | **11.43** *(-28%)* | **21.96%** *(-31%)* | **12.41** *(-34%)* | **14.21** *(-18%)* | **388.8** *(-11%)* |
| **Combined 6 Clips** (900 f) | ExMR *(HaMeR + SMPL-X)* | 13.23 | 19.20 | 15.78 | 27.61% | 18.91 | 12.16 | 297.3 |
| | **`mhr-mocap` v1.1** | **6.19** *(-53%)* | **11.02** *(-43%)* | **11.58** *(-27%)* | **19.65%** *(-29%)* | **12.95** *(-32%)* | **10.59** *(-13%)* | **285.4** *(-4%)* |

*(AIST++ 2,635-frame 3D GT check confirms zero body/foot/world regression: `W-MPJPE₁₀₀` `84.29 → 84.25 mm`, `Wrists` `87.03 → 86.93 mm`, `RTE` `1.65% → 1.65%`, `Tilt` `0.92° → 0.92°`.)*

### 5. Moving-Camera Benchmarks (3D GT Synthetic & Real Handheld Video)

- **Synthetic Moving-Camera 3D GT** (120 f, `+35°` pan + `0.80 m` lateral dolly + `+7°` VO pitch/roll drift observing planted → `+1.34 m` slide → `26.7 cm` parabolic hop):
  - `W-MPJPE₁₀₀`: `344.1 →` **`94.13 mm` (-73%)** | `WA-MPJPE₁₀₀`: `178.7 →` **`56.30 mm` (-68%)** | `RTE`: `9.63% →` **`3.09%` (3.1×)** | End Tilt: `4.10° →` **`0.32°` (12.8×)** | World Travel: `1.20 →` **`1.69 m`** *(GT `1.86 m`)*.
- **Real Handheld Moving-Camera Video** (300 f @ 60 fps, `static_cam=False`):
  - Auto-calibrated `f = 26.66 mm` (`scene_up_conf = 0.922`), floor plane residual cut **-44%** (`25.04 → 13.95 mm`), contact recall improved from `[35.7%, 65.3%]` to `[70.3%, 73.7%]`.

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
    G --> O["3-Stage Differentiable<br/>MHR PyTorch Optimizer<br/>(Body · Floor/Flight · Stage-C Hands)"]
    O --> W["World Grounding<br/>& Slide/Flight Integration"]
    W --> E["Exporters<br/>BVH · AMASS · results.npz/.pt · MP4"]
```

---

## Installation

### Requirements
- Linux with NVIDIA CUDA GPU (`>= 12 GB VRAM` recommended; tested on RTX 5090, CUDA 12.8 + PyTorch 2.8)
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
- `<stem>_incam.mp4`, `<stem>_global.mp4`, `<stem>_incam_global.mp4` — Optional mesh overlays & world views (when `nvdiffrast` is installed and `--no-render` is not set)

---

## Licensing

`mhr-mocap`'s original code is licensed under **Apache-2.0** ([LICENSE](LICENSE)). Downstream model weights and third-party libraries carry their own upstream licenses (including **YOLO11 AGPL-3.0**, **SAM 3D Body SAM License**, **Sapiens2**, **MHR Apache-2.0**, and vendored **MoGe-2 MIT**). Review [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before commercial redistribution.
