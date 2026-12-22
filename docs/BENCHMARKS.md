# `mhr-mocap` v1.1.0 — Full Benchmark Report

All 3D GT metrics below are computed by [`benchmarks/metrics3d.py`](../benchmarks/metrics3d.py) with raw per-clip results preserved in:
- [`benchmarks/aistpp_results.json`](../benchmarks/aistpp_results.json)
- [`benchmarks/aspset510_results.json`](../benchmarks/aspset510_results.json)
- [`benchmarks/aspset510_holdout_results.json`](../benchmarks/aspset510_holdout_results.json)
- [`benchmarks/hands_results.json`](../benchmarks/hands_results.json)

---

## Metric Definitions

- **MPJPE (mm):** Pelvis-aligned mean per-joint position error.
- **PA-MPJPE (mm):** Procrustes-aligned (scale + rotation + translation) MPJPE.
- **W-MPJPE₁₀₀ (mm):** World-space MPJPE over 100-frame sliding windows aligned by the first 2 frames' position and yaw (`WHAM` / `GVHMR` protocol).
- **WA-MPJPE₁₀₀ (mm):** World-space MPJPE over 100-frame windows aligned by full-window rigid alignment.
- **RTE (mm / %):** Root Trajectory Error over each clip (absolute mm and % of total travel distance).
- **World Y Std (mm):** Standard deviation of world vertical root error.
- **World ACC (m/s²):** World-space joint acceleration error against GT.
- **Floor Tilt (°):** Angular error between estimated floor/gravity normal and ground-truth world up vector.

---

## 1. AIST++ `pose_test` (All 10 Dance Genres, 2,635 Real 3D GT Frames @ 30 fps)

Stratified 10-genre subset of official `splits/pose_test.txt` (1 sequence per genre across viewpoints `c01`, `c02`, `c08`, `c09`, strided `60 → 30 fps` aligned 1:1 with `keypoints3d_optim`).
*Fairness note:* `SAM3DB_Raw` and `SAM3DB_Smooth` were given exact GT intrinsics `K` and GT camera rotation `R_w2c`; `mhr-mocap (autoK)` uses **zero** GT camera information.

### Aggregate Results (Frame-Weighted Mean, 2,635 Frames)

| Method | MPJPE₁₇ (mm ↓) | PA-MPJPE₁₇ (mm ↓) | Body-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | Local ACC (m/s² ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Tilt (° ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + R)* | 79.34 | 33.94 | 40.15 | 86.06 | 93.65 | 17.29 | 123.19 | 84.72 | 66.63 / 2.40% | 14.14 | 31.41 | *(GT)* |
| `SAM3DB_Smooth` *(GT K + R)* | 77.73 | 32.83 | 38.74 | **82.04** | 90.46 | 6.79 | 113.86 | 80.05 | 62.68 / 2.26% | 12.63 | 9.41 | *(GT)* |
| **`mhr-mocap` (`autoK`)** | 78.06 | 32.42 | 37.48 | 94.14 | 90.83 | 6.11 | 86.42 *(-29.8%)* | 69.05 | **42.96 / 1.49%** | **9.46** | 5.49 *(5.7×)* | 0.97° |
| **`mhr-mocap` (`knownK`)** | **75.85** | **32.11** | **37.00** | 90.57 | **87.03** | **6.10** | **84.29** *(-31.6%)* | **68.18** | 48.71 / 1.65% | 9.63 | **5.48** *(5.7×)* | **0.92°** |

### Per-Genre Breakdown (`SAM3DB_Raw` / `Smooth` → `mhr-mocap autoK` / `knownK`)

| Genre | Cam (`f_gt` / `f_auto`) | Frames | MPJPE₁₇ Raw/Sm → **`autoK` / `gtK`** | PA-MPJPE₁₇ Raw/Sm → **`autoK` / `gtK`** | W-MPJPE₁₀₀ Raw/Sm → **`autoK` / `gtK`** | ACC Raw → **`v5`** | Tilt (°) |
|---|---|---:|---:|---:|---:|---:|---:|
| Break (`gBR`) | `c01` (25.7 / 20.7) | 240 | 69.2 / **65.9** → 77.0 / 69.9 | 46.1 / **44.4** → 46.4 / 45.8 | 95.9 / 82.3 → 80.5 / **76.4** | 29.42 → **13.58** | 2.56° |
| House (`gHO`) | `c02` (30.9 / 26.4) | 213 | 88.4 / **86.6** → 88.7 / 89.5 | 39.9 / 38.7 → **38.1** / 38.2 | 152.9 / 127.5 → **62.7** / 64.3 | 23.94 → **9.61** | 0.48° |
| Ballet Jazz (`gJB`) | `c09` (30.2 / 23.6) | 288 | 94.9 / 93.9 → 93.9 / **88.3** | 34.6 / **34.2** → 34.6 / 34.3 | 180.1 / 172.5 → 175.1 / **151.4** | 13.59 → **5.31** | 0.84° |
| Street Jazz (`gJS`) | `c01` (29.4 / 22.5) | 288 | 57.9 / 56.8 → 56.8 / **52.0** | 29.6 / 29.1 → 26.4 / **25.8** | 123.0 / 115.3 → 60.9 / **57.7** | 12.57 → **3.51** | 2.04° |
| Krump (`gKR`) | `c08` (29.1 / 27.3) | 240 | 77.7 / 75.5 → 75.1 / **74.8** | 33.1 / **32.0** → 33.4 / 33.4 | 108.2 / 97.4 → 71.2 / **70.9** | 19.43 → **8.38** | 1.21° |
| LA Hip-Hop (`gLH`) | `c02` (30.7 / 26.2) | 288 | 73.8 / 72.1 → **69.7** / 70.3 | 32.4 / **31.0** → 32.5 / 32.2 | 112.4 / 105.3 → **57.4** / 61.4 | 17.86 → **5.95** | 0.24° |
| Lock (`gLO`) | `c01` (26.8 / 23.7) | 288 | 63.1 / 62.6 → 63.3 / **61.3** | 31.9 / 31.4 → 28.3 / **28.2** | 61.6 / **58.8** → 70.4 / 66.0 | 6.16 → **1.08** | 0.70° |
| Mid Hip-Hop (`gMH`) | `c09` (29.5 / 25.7) | 262 | 80.3 / **78.7** → 79.2 / 79.0 | 36.3 / **34.7** → 35.0 / 34.8 | 123.6 / 113.1 → **101.1** / 105.3 | 18.81 → **6.95** | 0.22° |
| Pop (`gPO`) | `c08` (31.4 / 27.6) | 240 | 105.5 / **104.0** → 109.0 / 108.2 | 27.8 / **26.5** → 26.7 / **26.5** | 161.1 / 159.9 → 104.2 / **103.7** | 14.82 → **3.86** | 0.65° |
| Waack (`gWA`) | `c01` (28.5 / 22.1) | 288 | 87.3 / 85.4 → 75.3 / **73.4** | 30.3 / 28.7 → 26.1 / **25.4** | 120.1 / 109.6 → **75.3** / 82.0 | 20.12 → **5.03** | 0.35° |

---

## 2. ASPset-510 `test` (24 Outdoor Vicon Clips, 2,911 Real 3D GT Frames @ 25 fps)

24 outdoor sports clips across both held-out Vicon subjects (`1e28`, `8a59`) and all 3 4K cameras (`left`, `mid`, `right`, subject at `17–20 m` distance), split into 12 dev clips and **12 strictly unseen holdout clips**.

### Combined 24-Clip Aggregate (2,911 Frames)

| Method | MPJPE₁₃ (mm ↓) | Limbs-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | Local ACC (m/s² ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Tilt (° ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + R)* | 62.41 | 39.24 | 81.79 | 81.09 | 13.27 | 337.22 | 222.35 | 224.03 / 7.12% | 21.59 | 74.41 | *(GT)* |
| `SAM3DB_Smooth` *(GT K + R)* | 61.78 | 39.39 | **81.54** | 79.69 | 9.13 | 322.20 | 206.39 | 207.79 / 6.69% | 21.45 | 19.09 | *(GT)* |
| **`mhr-mocap` (`autoK`)** | 61.23 | 39.08 | 89.13 | 74.49 | **9.06** | 214.40 *(-36.4%)* | **110.56** *(-50.3%)* | 125.13 / **2.89%** | **18.61** | **8.58** *(8.7×)* | 1.97° |
| **`mhr-mocap` (`knownK`)** | **60.73** | **38.91** | 88.03 | **73.91** | 9.08 | **201.46** *(-40.3%)* | 115.21 *(-48.2%)* | **115.28** / 3.05% | 19.47 | 8.65 *(8.6×)* | **1.91°** |

### Dev Split (12 Clips, 1,315 Frames) vs Strictly Unseen Holdout Split (12 Clips, 1,596 Frames)

| Split | Method | MPJPE₁₃ ↓ | Limbs-12 PA ↓ | Ankles ↓ | Wrists ↓ | W-MPJPE₁₀₀ ↓ | WA-MPJPE₁₀₀ ↓ | RTE (mm / %) ↓ | World ACC ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev (12 clips)** | `SAM3DB_Raw` | 59.00 | 35.24 | 76.71 | 73.61 | 372.51 | 225.46 | 231.00 / 7.55% | 81.30 |
| **Dev (12 clips)** | `mhr-mocap (autoK)` | 59.25 | 35.27 | 84.99 | 69.05 | 219.46 | **99.34** | **100.92 / 2.51%** | **8.94** |
| **Dev (12 clips)** | `mhr-mocap (knownK)` | **58.79** | **35.16** | 84.61 | **68.69** | **211.14** | 110.29 | 116.39 / 3.25% | 9.02 |
| **Unseen Holdout (12 clips)** | `SAM3DB_Raw` | 65.22 | 42.54 | 85.97 | 87.26 | 308.14 | 219.79 | 218.28 / 6.77% | 68.74 |
| **Unseen Holdout (12 clips)** | `SAM3DB_Smooth` | 64.64 | 42.69 | **85.75** | 85.95 | 294.63 | 205.28 | 203.81 / 6.35% | 18.39 |
| **Unseen Holdout (12 clips)** | **`mhr-mocap (autoK)`** | 62.86 | 42.22 | 92.55 | 78.98 | 210.23 | 119.81 | 145.07 / 3.21% | **8.27** |
| **Unseen Holdout (12 clips)** | **`mhr-mocap (knownK)`** | **62.32** | **41.99** | 90.85 | **78.21** | **193.49** | **119.26** | **114.36 / 2.90%** | 8.36 |

*(Note: On ASPset-510 `PA-MPJPE₁₃`, MHR's skeleton `c_neck` sits `29.6 mm` below MHR-70's surface `kps70[69]`; on the 12 limb joints, `mhr-mocap` outperforms both Raw and Smoothed SAM 3D Body in both `autoK` and `knownK` modes.)*

---

## 3. Real Dance Head-to-Head vs ExMR (6 Clips, 1,258 Frames)

Evaluated with an **independent held-out 2D pose detector (RTMW-x)** and dense optical-flow ground-truth foot slip:

| Clip (Frames) | RTMW-x All (px ↓) ExMR → **`mhr-mocap`** | RTMW-x Feet (px ↓) ExMR → **`mhr-mocap`** | RTMW-x Legs (px ↓) ExMR → **`mhr-mocap`** | Grounded Y Drift (cm ↓) ExMR → **`mhr-mocap`** | Planted Skate (m/s ↓) ExMR → **`mhr-mocap`** | Gravity Spread (° ↓) ExMR → **`mhr-mocap`** |
|---|---:|---:|---:|---:|---:|---:|
| `Shuffle47_01_running_man` (103) | 15.55 → **10.07** (-35%) | 15.27 → **7.81** (-49%) | 18.28 → **11.17** (-39%) | 8.71 → **1.98** (4.4×) | 0.559 → **0.417** (-25%) | 1.54 → **0.89** |
| `Shuffle47_16_t_step_heel_toe` (120) | 13.14 → **6.82** (-48%) | 14.25 → **6.71** (-53%) | 18.95 → **7.74** (-59%) | 5.10 → **1.14** (4.5×) | 0.655 → **0.510** (-22%) | 0.89 → **0.71** |
| `Shuffle47_22_spongebob_hop` (120) | 14.13 → **7.84** (-45%) | 16.22 → **10.11** (-38%) | 19.41 → **9.27** (-52%) | 19.36 → **13.09** (-32%) | 0.909 → **0.846** (-7%) | 1.94 → **0.88** |
| `Shuffle47_07_spin` (120) | 15.75 → **10.70** (-32%) | 16.13 → **9.04** (-44%) | 19.14 → **12.12** (-37%) | 15.37 → **3.56** (4.3×) | 0.805 → **0.642** (-20%) | 1.26 → **1.05** |
| `trend_aeroplane` (471) | 16.08 → **8.28** (-49%) | 15.22 → **8.22** (-46%) | 22.17 → **10.15** (-54%) | 16.54 → **3.59** (4.6×) | 0.098 → **0.092** (-6%) | 2.97 → **0.58** |
| `trend_huss_huss_huss` (324) | 13.44 → **7.83** (-42%) | 14.56 → **7.51** (-48%) | 19.91 → **10.39** (-48%) | 6.79 → **2.58** (2.6×) | 0.079 → **0.074** (-6%) | 2.71 → **0.52** |
| **6-Clip Mean** | **14.68 → 8.59 (-41%)** | **15.27 → 8.23 (-46%)** | **19.64 → 10.14 (-48%)** | **11.98 → 4.32 (-64%)** | **0.518 → 0.430 (-17%)** | **1.88 → 0.77 (-59%)** |

Visual comparisons of `Running Man`, `Spongebob Shuffle Hop`, and `Aeroplane` are embedded in [README.md](../README.md) under [`docs/assets/`](assets/).

---

## 4. Moving-Camera Benchmarks

### Synthetic Moving-Camera 3D GT (120 Frames, `+35°` Pan + `0.80 m` Dolly + `+7°` VO Pitch/Roll Drift)

| Solver Variant | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | Grounded Y Std (mm ↓) | End Tilt (° ↓) | Hop Peak (mm, GT 267.1) | World Travel (m, GT 1.86) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 (drifting VO, no slide/flight integration) | 344.07 | 178.69 | 203.85 / 9.63% | 123.25 | 122.79 | 4.10° | 143.1 | 1.20 |
| v4 (+ MoGe-2 gravity-anchored VO) | 172.70 | 140.94 | 186.24 / 8.80% | 26.89 | 22.84 | 0.33° | 242.0 | 1.35 |
| **v5 (`mhr-mocap` v1.0.0: + slide-flow & ballistic world integration)** | **94.13 (-73%)** | **56.30 (-68%)** | **65.37 / 3.09% (3.1×)** | **26.78 (-78%)** | **22.81 (-81%)** | **0.32° (12.8×)** | **242.6** | **1.69** |

### Real Handheld Moving-Camera Video (300 Frames @ 60 fps)

- Auto-calibrated effective focal length: `26.66 mm` (`scene_up_conf = 0.922`), reprojection error `5.50 px`
- Floor plane residual reduced from `25.04 mm` to **`13.95 mm` (-44%)**; contact recall improved from `[35.7%, 65.3%]` to `[70.3%, 73.7%]`.

---

## 5. Expressive Hand Articulation Benchmark vs ExMR (6 Clips, 900 Frames)

Evaluated across all **42 hand keypoints** (2 wrists + 40 finger joints) using 100% held-out **RTMW-x** (`finger_rel` subtracts wrist offset to isolate pure wrist orientation + finger articulation) and **wrist-relative 3D finger acceleration & jerk**. Split into 4 dev clips (`600 f`) and **2 strictly unseen holdout clips** (`300 f`: `trend_mi_chico`, `trend_swim`). Raw JSON: [`benchmarks/hands_results.json`](../benchmarks/hands_results.json).

| Clip (Split, Frames) | SAM3DB `hand_valid` v1.0 → v1.1 | Hand-42 Abs (px ↓) ExMR → **`v1.1`** | Wrist (px ↓) ExMR → **`v1.1`** | Finger-Rel (px ↓) ExMR → **`v1.1`** | Tip-Rel (px ↓) ExMR → **`v1.1`** | 3D Acc (m/s² ↓) ExMR → **`v1.1`** |
|---|---:|---:|---:|---:|---:|---:|
| `trend_babydoll` (Dev, 150) | 82.4% → **99.0%** | 16.89 → **10.11** | 14.17 → **8.80** | 14.60 → **11.87** | 16.85 → **12.36** | **5.94** → 6.47 |
| `trend_wyw_trend` (Dev, 150) | 66.3% → **83.0%** | 29.94 → **14.75** | 18.84 → **7.63** | 24.73 → **14.31** | 30.30 → **18.26** | 6.60 → **6.05** |
| `trend_aeroplane` (Dev, 150) | 72.7% → **94.7%** | 19.37 → **11.07** | 14.94 → **7.89** | 14.35 → **13.12** | 18.12 → **14.11** | 13.58 → **11.92** |
| `trend_beat_it` (Dev, 150) | 52.7% → **80.7%** | 11.24 → **7.63** | 9.33 → **2.92** | 9.06 → **7.32** | 10.32 → **8.16** | 12.15 → **10.68** |
| `trend_mi_chico` (**Unseen**, 150) | **96.4%** | 15.28 → **9.12** | 8.55 → **4.59** | 13.48 → **8.94** | 17.50 → **10.50** | 19.06 → **14.70** |
| `trend_swim` (**Unseen**, 150) | **93.7%** | 22.47 → **13.43** | 13.58 → **5.31** | 18.47 → **13.92** | 20.36 → **14.33** | 15.66 → **13.72** |
| **Combined 6-Clip Mean (900 f)** | **91.2%** | **19.20 → 11.02 (-43%)** | **13.23 → 6.19 (-53%)** | **15.78 → 11.58 (-27%)** | **18.91 → 12.95 (-32%)** | **12.16 → 10.59 (-13%)** |

### AIST++ `pose_test` 3D GT Regression Check (v1.0 → v1.1, 2,635 Frames, `knownK`)

| Metric | v1.0 | **v1.1** | Delta |
|---|---:|---:|---:|
| `MPJPE₁₇` (mm) | 75.85 | 75.89 | +0.04 mm |
| `PA-MPJPE₁₇` (mm) | 32.11 | 32.14 | +0.03 mm |
| `Wrists MPJPE` (mm) | 87.03 | **86.93** | **-0.10 mm** |
| `W-MPJPE₁₀₀` (mm) | 84.29 | **84.25** | **-0.04 mm** |
| `WA-MPJPE₁₀₀` (mm) | 68.18 | 68.22 | +0.04 mm |
| `RTE` (%) | 1.65% | 1.65% | 0.00% |
| `World ACC` (m/s²) | 5.48 | 5.49 | +0.01 |
| `Floor Tilt` (°) | 0.92° | 0.92° | 0.00° |

---

## 6. Solver Evolution (`v1 → v5 / v1.1`)

| Version | Key Algorithmic Addition | AIST++ `knownK` W100 / PA / Tilt | AIST++ `autoK`/`defK` W100 / RTE | ASPset Dev (12c) `knownK` W100 / WA100 | ASPset Dev (12c) `autoK`/`defK` W100 / WA100 | Real Dance Skate (6c) |
|---|---|---|---|---|---|---|
| **v1** | Initial GPU MHR sequence BA | 100.98 / 35.61 / — | — | — | — | — |
| **v2** | Freeze Stage-B identity, grazing ray ramp, floorwork guard | 99.77 / 36.69 / — | — | 332.28 / — | — | — |
| **v3** | Anisotropic 3D depth prior (`5×` along `Z`), balanced `w_prior_scale` | 86.85 / 32.24 / 4.30° | 105.39 / 95.73 | 265.59 / 149.08 | 354.88 / 190.57 | 0.484 |
| **v4** | MoGe-2 auto FOV & floor normal Bayesian fusion, gravity-anchored VO, inversion guard, touchdown flow pin | 84.70 / 32.24 / 0.92° | 87.37 / 43.64 | 255.99 / 143.26 | 250.92 / 120.47 | 0.434 |
| **v5 (v1.0.0)** | Planted-segment centroid pinning, Newton's 1st Law flight inertia, grazing-angle velocity guard, depth-scaled `cam_t`, slide/flight moving-cam `world.py` | **84.29 / 32.11 / 0.92°** | **86.42 / 42.96** | **211.14 / 110.29** | **219.46 / 99.34** | **0.430** |
