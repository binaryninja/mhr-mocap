# `mhr-mocap` v1.2.0 — Full Benchmark Report

All 3D GT metrics below are computed by [`benchmarks/metrics3d.py`](../benchmarks/metrics3d.py) with raw per-clip results preserved in:
- [`benchmarks/aistpp_results.json`](../benchmarks/aistpp_results.json)
- [`benchmarks/aspset510_results.json`](../benchmarks/aspset510_results.json)
- [`benchmarks/aspset510_holdout_results.json`](../benchmarks/aspset510_holdout_results.json)
- [`benchmarks/real_dance_results.json`](../benchmarks/real_dance_results.json)
- [`benchmarks/hands_results.json`](../benchmarks/hands_results.json)
- [`benchmarks/moving_cam_synth_results.json`](../benchmarks/moving_cam_synth_results.json)

---

## Metric Definitions

- **MPJPE (mm):** Pelvis-aligned mean per-joint position error.
- **PA-MPJPE (mm):** Procrustes-aligned (scale + rotation + translation) MPJPE.
- **W-MPJPE₁₀₀ (mm):** World-space MPJPE over non-overlapping 100-frame chunks (skipping tail chunks `< 10` frames), aligned per chunk by rigid SE(3) Procrustes alignment on the first 2 frames (`WHAM` / `GVHMR` protocol).
- **WA-MPJPE₁₀₀ (mm):** World-space MPJPE over non-overlapping 100-frame chunks aligned by one rigid SE(3) transform over the entire chunk.
- **RTE (mm / %):** Root Trajectory Error over each clip after full-sequence rigid SE(3) root alignment (absolute mm and % of total GT root path length, clamped at `>= 0.5 m`).
- **World Y Std (mm):** Standard deviation of world vertical root error.
- **World ACC (m/s²):** World-space joint acceleration error against GT after full-sequence rigid SE(3) alignment.
- **Floor Tilt (°):** Angular error between estimated floor/gravity normal and ground-truth world up vector.

> **Benchmark scope & aggregation notes:** All JSON numbers below were recorded on **`v1.2.0`** (single-person pipeline). AIST++ (10-clip subset) and ASPset-510 (24-clip subset) report **frame-weighted means** on static-camera 3D GT against raw/smoothed SAM 3D Body. Real Dance (6 clips) and Expressive Hands (6 clips) report **unweighted clip means** on held-out 2D `RTMW-x` keypoints + optical flow (not 3D GT). Head-to-head 3D GT comparisons against moving-camera / whole-body methods (`GVHMR`, `WHAM`, `PromptHMR`, `ExMR`) on `EMDB`/`RICH`/`MOYO`/`ARCTIC` and multi-person 3D GT datasets are not yet included.

---

## 1. AIST++ `pose_test` (All 10 Dance Genres, 2,635 Real 3D GT Frames @ 30 fps)

Stratified 10-genre subset of official `splits/pose_test.txt` (1 sequence per genre across viewpoints `c01`, `c02`, `c08`, `c09`, strided `60 → 30 fps` aligned 1:1 with `keypoints3d_optim`).
*Fairness note:* `SAM3DB_Raw` and `SAM3DB_Smooth` were given exact GT intrinsics `K` and GT camera rotation `R_w2c`; `mhr-mocap (autoK)` uses **zero** GT camera information.

### Aggregate Results (Frame-Weighted Mean, 2,635 Frames)

| Method | MPJPE₁₇ (mm ↓) | PA-MPJPE₁₇ (mm ↓) | Body-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | Local ACC (m/s² ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Tilt (° ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + R)* | 79.35 | 33.94 | 40.15 | 86.06 | 93.65 | 17.28 | 123.19 | 84.72 | 66.62 / 2.40% | 14.14 | 31.41 | *(GT)* |
| `SAM3DB_Smooth` *(GT K + R)* | 77.74 | 32.83 | 38.75 | **82.05** | 90.46 | 6.79 | 113.86 | 80.05 | 62.67 / 2.26% | 12.63 | 9.41 | *(GT)* |
| `mhr-mocap` v1.1 (`autoK`) | 78.06 | 32.42 | 37.48 | 94.14 | 90.83 | 6.11 | 86.42 | 69.05 | 42.96 / 1.49% | **9.46** | 5.49 | 0.97° |
| `mhr-mocap` v1.1 (`knownK`) | 75.85 | 32.11 | 37.00 | 90.57 | **87.03** | 6.10 | 84.29 | 68.18 | 48.71 / 1.65% | 9.63 | 5.48 | 0.92° |
| **`mhr-mocap` v1.2 (`autoK`)** | 77.65 | 31.59 | 36.54 | 91.97 | 90.80 | 6.07 | 84.59 *(-31.3%)* | 67.79 | **41.78 / 1.44%** | 10.23 | **5.41** *(5.8×)* | 0.85° |
| **`mhr-mocap` v1.2 (`knownK`)** | **75.59** | **31.27** | **36.05** | 88.21 | 87.37 | **6.06** | **82.44** *(-33.1%)* | **67.00** | 47.80 / 1.61% | 10.64 | **5.41** *(5.8×)* | **0.79°** |

### Per-Genre Breakdown (`SAM3DB_Raw` / `Smooth` → `mhr-mocap v1.2 autoK` / `knownK`)

| Genre | Cam (`f_gt` / `f_auto`) | Frames | MPJPE₁₇ Raw/Sm → **`autoK` / `gtK`** | PA-MPJPE₁₇ Raw/Sm → **`autoK` / `gtK`** | W-MPJPE₁₀₀ Raw/Sm → **`autoK` / `gtK`** | ACC Raw → **`v1.2`** | Tilt (°) |
|---|---|---:|---:|---:|---:|---:|---:|
| Break (`gBR`) | `c01` (25.7 / 20.7) | 240 | 69.2 / 65.9 → 68.9 / **64.0** | 46.1 / 44.4 → 43.5 / **43.1** | 95.9 / 82.3 → 72.4 / **71.4** | 29.42 → **13.48** | 0.62° |
| House (`gHO`) | `c02` (30.9 / 26.4) | 213 | 88.4 / **86.6** → 89.2 / 89.6 | 39.9 / 38.7 → **37.5** / 37.6 | 152.9 / 127.5 → **58.2** / 59.7 | 23.93 → **10.09** | 0.59° |
| Ballet Jazz (`gJB`) | `c09` (30.2 / 23.6) | 288 | 94.9 / 94.0 → 95.2 / **89.9** | 34.6 / 34.2 → 33.7 / **33.4** | 180.1 / 172.5 → 174.9 / **151.8** | 13.57 → **5.33** | 1.05° |
| Street Jazz (`gJS`) | `c01` (29.4 / 22.5) | 288 | 57.9 / 56.9 → 56.0 / **51.4** | 29.6 / 29.1 → 25.9 / **25.3** | 123.0 / 115.4 → 60.1 / **56.0** | 12.58 → **3.51** | 1.81° |
| Krump (`gKR`) | `c08` (29.1 / 27.3) | 240 | 77.7 / 75.6 → 74.3 / **74.0** | 33.1 / 32.0 → **31.9** / **31.9** | 108.2 / 97.4 → **67.8** / 68.2 | 19.41 → **8.42** | 1.17° |
| LA Hip-Hop (`gLH`) | `c02` (30.7 / 26.2) | 288 | 73.9 / 72.1 → **70.7** / 71.1 | 32.4 / **31.0** → 32.2 / 31.8 | 112.4 / 105.3 → **56.0** / 58.5 | 17.86 → **5.80** | 0.33° |
| Lock (`gLO`) | `c01` (26.8 / 23.7) | 288 | 63.1 / 62.6 → 63.0 / **60.7** | 31.9 / 31.4 → 27.6 / **27.4** | 61.6 / **58.8** → 70.9 / 64.5 | 6.16 → **1.00** | 0.82° |
| Mid Hip-Hop (`gMH`) | `c09` (29.5 / 25.7) | 262 | 80.4 / **78.7** → 79.2 / 79.2 | 36.3 / 34.7 → **34.0** / **34.0** | 123.7 / 113.1 → **99.3** / 103.0 | 18.81 → **6.78** | 0.36° |
| Pop (`gPO`) | `c08` (31.4 / 27.6) | 240 | 105.5 / **104.0** → 106.3 / 105.5 | 27.8 / 26.5 → 25.8 / **25.7** | 161.1 / 159.9 → 102.0 / **101.6** | 14.82 → **3.60** | 0.59° |
| Waack (`gWA`) | `c01` (28.5 / 22.1) | 288 | 87.3 / 85.5 → 79.6 / **77.3** | 30.3 / 28.7 → 26.5 / **25.6** | 120.0 / 109.6 → **76.9** / 84.5 | 20.12 → **4.96** | 0.47° |

---

## 2. ASPset-510 `test` (24 Outdoor Vicon Clips, 2,911 Real 3D GT Frames @ 25 fps)

24 outdoor sports clips across both held-out Vicon subjects (`1e28`, `8a59`) and all 3 4K cameras (`left`, `mid`, `right`, subject at `17–20 m` distance), split into 12 dev clips and **12 strictly unseen holdout clips**.

### Combined 24-Clip Aggregate (2,911 Frames)

| Method | MPJPE₁₃ (mm ↓) | PA-MPJPE₁₃ (mm ↓) | Limbs-12 PA (mm ↓) | Ankles (mm ↓) | Wrists (mm ↓) | Local ACC (m/s² ↓) | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | World ACC (m/s² ↓) | Tilt (° ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + R)* | 62.41 | 39.27 | 39.23 | 81.79 | 81.09 | 13.27 | 337.23 | 222.35 | 224.04 / 7.12% | 21.59 | 74.42 | *(GT)* |
| `SAM3DB_Smooth` *(GT K + R)* | 61.77 | 39.37 | 39.37 | **81.54** | 79.69 | 9.13 | 322.22 | 206.39 | 207.81 / 6.69% | 21.45 | 19.09 | *(GT)* |
| `mhr-mocap` v1.1 (`autoK`) | 61.23 | 39.74 | 39.08 | 89.13 | 74.49 | **9.06** | 214.40 | 110.56 | 125.13 / 2.89% | **18.61** | **8.58** | 1.97° |
| `mhr-mocap` v1.1 (`knownK`) | 60.73 | 39.61 | 38.91 | 88.03 | **73.91** | 9.08 | 201.46 | 115.21 | 115.28 / 3.05% | 19.47 | 8.65 | 1.91° |
| **`mhr-mocap` v1.2 (`autoK`)** | 60.89 | 38.64 | 38.10 | 89.53 | 75.94 | 9.09 | 207.07 *(-38.6%)* | **106.94** *(-51.9%)* | 122.58 / **2.73%** | 18.62 | 8.61 *(8.6×)* | 1.53° |
| **`mhr-mocap` v1.2 (`knownK`)** | **60.41** | **38.45** | **37.86** | 88.16 | 75.51 | 9.10 | **190.57** *(-43.5%)* | 109.16 *(-50.9%)* | **109.44 / 2.73%** | 19.12 | 8.67 *(8.6×)* | **1.51°** |

### Dev Split (12 Clips, 1,315 Frames) vs Strictly Unseen Holdout Split (12 Clips, 1,596 Frames)

| Split | Method | MPJPE₁₃ ↓ | PA-MPJPE₁₃ ↓ | Limbs-12 PA ↓ | Ankles ↓ | Wrists ↓ | W-MPJPE₁₀₀ ↓ | WA-MPJPE₁₀₀ ↓ | RTE (mm / %) ↓ | Tilt (°) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev (12 clips)** | `SAM3DB_Raw` | 59.00 | 35.53 | 35.23 | **76.71** | 73.61 | 372.59 | 225.47 | 231.02 / 7.55% | *(GT)* |
| **Dev (12 clips)** | `mhr-mocap` v1.2 (`autoK`) | 58.21 | 35.09 | 34.18 | 84.66 | **69.72** | 210.69 | **95.33** | **97.52 / 2.25%** | 1.45° |
| **Dev (12 clips)** | **`mhr-mocap` v1.2 (`knownK`)** | **57.89** | **34.98** | **34.02** | 83.77 | 69.79 | **197.00** | 101.12 | 106.32 / 2.64% | **1.42°** |
| **Unseen Holdout (12 clips)** | `SAM3DB_Raw` | 65.22 | 42.35 | 42.52 | 85.97 | 87.26 | 308.09 | 219.78 | 218.28 / 6.77% | *(GT)* |
| **Unseen Holdout (12 clips)** | `SAM3DB_Smooth` | 64.63 | 42.46 | 42.67 | **85.75** | 85.95 | 294.60 | 205.27 | 203.81 / 6.35% | *(GT)* |
| **Unseen Holdout (12 clips)** | **`mhr-mocap` v1.2 (`autoK`)** | 63.09 | 41.56 | 41.32 | 93.55 | 81.06 | 204.08 | 116.51 | 143.23 / 3.12% | 1.60° |
| **Unseen Holdout (12 clips)** | **`mhr-mocap` v1.2 (`knownK`)** | **62.49** | **41.31** | **41.02** | 91.77 | **80.22** | **185.26** | **115.79** | **112.02 / 2.80%** | **1.58°** |

---

## 3. Real Dance Head-to-Head vs ExMR (6 Clips, 1,258 Frames)

Evaluated with an **independent held-out 2D pose detector (RTMW-x)** and dense optical-flow ground-truth foot slip (raw JSON: [`benchmarks/real_dance_results.json`](../benchmarks/real_dance_results.json)):

| Clip (Frames) | RTMW-x All (px ↓) ExMR → **`v1.2`** | RTMW-x Feet (px ↓) ExMR → **`v1.2`** | RTMW-x Legs (px ↓) ExMR → **`v1.2`** | RTMW-x Arms (px ↓) ExMR → **`v1.2`** | Grounded Y Drift (cm ↓) ExMR → **`v1.2`** | Planted Skate (m/s ↓) ExMR → **`v1.2`** | Global Acc (m/s² ↓) ExMR → **`v1.2`** | Global Jerk (m/s³ ↓) ExMR → **`v1.2`** | Gravity (° ↓) ExMR → **`v1.2`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Shuffle47_01_running_man` (103) | 15.62 → **10.03** | 15.32 → **7.83** | 18.36 → **12.04** | 20.48 → **15.15** | 8.71 → **1.80** | 0.559 → **0.440** | 13.30 → **12.51** | 265.4 → **240.3** | 1.54 → **1.04** |
| `Shuffle47_16_t_step_heel_toe` (120) | 13.14 → **6.98** | 14.24 → **6.76** | 18.97 → **8.73** | 10.71 → **5.29** | 5.10 → **1.12** | 0.664 → **0.529** | 5.74 → **5.50** | 104.3 → **103.9** | 0.89 → **0.80** |
| `Shuffle47_22_spongebob_hop` (120) | 14.07 → **7.87** | 16.09 → **10.11** | 19.36 → **10.26** | 14.28 → **7.15** | 19.36 → **13.12** | 0.906 → **0.832** | 17.01 → **16.48** | 337.2 → **296.4** | 1.94 → **1.08** |
| `Shuffle47_07_spin` (120) | 15.85 → **10.62** | 16.23 → **9.05** | 19.16 → **13.14** | 19.04 → **13.99** | 15.37 → **3.43** | 0.755 → **0.662** | 14.70 → **13.89** | 303.0 → **287.7** | 1.26 → **1.26** |
| `trend_aeroplane` (471) | 16.05 → **8.28** | 15.22 → **8.21** | 22.12 → **11.64** | 15.58 → **7.15** | 16.54 → **3.53** | 0.094 → **0.089** | 6.64 → **6.40** | 113.7 → **108.0** | 2.97 → **0.64** |
| `trend_huss_huss_huss` (324) | 13.48 → **7.72** | 14.72 → **7.62** | 19.86 → **11.20** | 12.04 → **5.73** | 6.79 → **2.61** | 0.087 → **0.081** | 8.69 → **8.33** | 160.7 → **144.6** | 2.71 → **0.58** |
| **6-Clip Mean** *(unweighted)* | **14.70 → 8.58 (-42%)** | **15.30 → 8.26 (-46%)** | **19.64 → 11.17 (-43%)** | **15.35 → 9.08 (-41%)** | **11.98 → 4.27 (-64%)** | **0.511 → 0.439 (-14%)** | **11.01 → 10.52 (-4%)** | **214.1 → 196.8 (-8%)** | **1.88 → 0.90 (-52%)** |

*Additional diagnostics preserved in `real_dance_results.json`:* `bone_len_std_mm` is `2.51–3.62 mm` for `mhr-mocap` vs `0.16–0.22 mm` for ExMR (driven by anatomical surface-regressed elbow landmarks `kps70[:, 7:9]` and MHR pose-dependent correctives; exported BVH uses rigid skeletal offsets with `< 0.5 mm` FK error). `floor_pen_mm` is `0.00 mm` for both methods across all 6 clips.

---

## 4. Moving-Camera Benchmarks

### Synthetic Moving-Camera 3D GT (120 Frames, `+35°` Pan + `0.80 m` Dolly + `+7°` VO Pitch/Roll Drift)

Raw JSON: [`benchmarks/moving_cam_synth_results.json`](../benchmarks/moving_cam_synth_results.json).

| Solver Variant | W-MPJPE₁₀₀ (mm ↓) | WA-MPJPE₁₀₀ (mm ↓) | RTE (mm / % ↓) | World Y Std (mm ↓) | End Tilt (° ↓) | Hop Peak (mm, GT 267.0) | World Travel (m, GT 1.856) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 (drifting VO, no slide/flight integration) | 344.07 | 178.69 | 203.85 / 9.63% | 123.25 | 4.10° | 143.1 | 1.20 |
| v4 (+ MoGe-2 gravity-anchored VO) | 172.70 | 140.94 | 186.24 / 8.80% | 26.89 | 0.33° | 242.0 | 1.35 |
| v5 (`mhr-mocap` v1.0/v1.1: + slide-flow & ballistic world integration) | 94.13 | 56.30 | 65.37 / 3.09% | 26.78 | **0.32°** | 242.6 | 1.69 |
| **`mhr-mocap` v1.2 (+ grounded-inferred dolly velocity across flight)** | **80.95 (-76%)** | **54.33 (-70%)** | **60.33 / 2.85% (3.4×)** | **24.79 (-80%)** | 0.34° *(12×)* | **244.0** | **1.835** |

*(Note: `moving_cam_synth_results.json` preserves the `v1.2` result, including `world_acc_err_mps2 = 35.34 m/s²`; earlier `v3/v4/v5` rows are historical progression numbers.)*

### Real Handheld Moving-Camera Video (300 Frames @ 60 fps)

- Auto-calibrated effective focal length: `26.66 mm` (`scene_up_conf = 0.856`), reprojection error `5.82 px`
- Floor plane residual `15.26 mm` (down from `25.04 mm` before gravity-anchored VO); contact recall `[69.7%, 69.7%]`.

---

## 5. Expressive Hand Articulation Benchmark vs ExMR (6 Clips, 900 Frames)

Evaluated across all **42 hand keypoints** (2 wrists + 40 finger joints) using 100% held-out **RTMW-x** (`finger_rel` subtracts wrist offset to isolate pure wrist orientation + finger articulation) and **wrist-relative 3D finger acceleration & jerk**. Split into 4 dev clips (`600 f`) and **2 strictly unseen holdout clips** (`300 f`: `trend_mi_chico`, `trend_swim`). Raw JSON: [`benchmarks/hands_results.json`](../benchmarks/hands_results.json).

| Clip (Split, Frames) | Hand-42 Abs (px ↓) ExMR → **`v1.2`** | Wrist (px ↓) ExMR → **`v1.2`** | Finger-Rel (px ↓) ExMR → **`v1.2`** | Tip-Rel (px ↓) ExMR → **`v1.2`** | 3D Acc (m/s² ↓) ExMR → **`v1.2`** | 3D Jerk (m/s³ ↓) ExMR → **`v1.2`** |
|---|---:|---:|---:|---:|---:|---:|
| `trend_babydoll` (Dev, 150) | 16.89 → **10.13** | 14.17 → **8.86** | 14.60 → **12.04** | 16.85 → **12.40** | 5.94 → **5.23** | 136.2 → **128.0** |
| `trend_wyw_trend` (Dev, 150) | 29.94 → **14.72** | 18.84 → **7.56** | 24.73 → **14.14** | 30.30 → **17.89** | 6.60 → **5.36** | 140.6 → **121.6** |
| `trend_aeroplane` (Dev, 150) | 19.37 → **10.91** | 14.94 → **7.84** | 14.35 → **12.96** | 18.12 → **13.97** | 13.58 → **10.32** | 330.6 → **257.6** |
| `trend_beat_it` (Dev, 150) | 11.24 → **7.54** | 9.33 → **2.89** | 9.06 → **7.46** | 10.32 → **8.16** | 12.15 → **9.21** | 301.9 → **225.1** |
| `trend_mi_chico` (**Unseen**, 150) | 15.28 → **9.09** | 8.55 → **4.60** | 13.48 → **8.95** | 17.50 → **10.44** | 19.06 → **13.01** | 477.8 → **322.6** |
| `trend_swim` (**Unseen**, 150) | 22.47 → **13.47** | 13.58 → **5.28** | 18.47 → **13.96** | 20.36 → **14.52** | 15.66 → **12.41** | 396.4 → **323.8** |
| **Combined 6-Clip Mean (900 f)** | **19.20 → 10.98 (-43%)** | **13.23 → 6.17 (-53%)** | **15.78 → 11.58 (-27%)** | **18.91 → 12.90 (-32%)** | **12.16 → 9.26 (-24%)** | **297.3 → 229.8 (-23%)** |

---

## 6. Solver Evolution (`v1 → v1.2.0`)

| Version | Key Algorithmic Addition | AIST++ `knownK` W100 / PA / Tilt | AIST++ `autoK` W100 / RTE | ASPset Dev (12c) `knownK` W100 / WA100 | ASPset Holdout (12c) `knownK` W100 / Tilt | Hands 6c Acc / Jerk |
|---|---|---|---|---|---|---|
| **v1** | Initial GPU MHR sequence BA | 100.98 / 35.61 / — | — | — | — | — |
| **v2** | Freeze Stage-B identity, grazing ray ramp, floorwork guard | 99.77 / 36.69 / — | — | 332.28 / — | — | — |
| **v3** | Anisotropic 3D depth prior (`5×` along `Z`), balanced `w_prior_scale` | 86.85 / 32.24 / 4.30° | 105.39 / 95.73 | 265.59 / 149.08 | — | — |
| **v4** | MoGe-2 auto FOV & floor normal Bayesian fusion, gravity-anchored VO | 84.70 / 32.24 / 0.92° | 87.37 / 43.64 | 255.99 / 143.26 | — | — |
| **v1.0.0 (v5)** | Planted centroid pinning, Newton's 1st Law flight inertia, slide/flight world | 84.29 / 32.11 / 0.92° | 86.42 / 42.96 | 211.14 / 110.29 | 193.49 / 1.96° | 10.58 / 306.1 *(dev)* |
| **v1.1.0** | Sapiens2-anchored hand crops, decoupled finger/scale fusion, Stage-C hands | 84.25 / 32.14 / 0.92° | 86.42 / 42.96 | 211.14 / 110.29 | 193.49 / 1.96° | 10.59 / 285.4 |
| **v1.2.0** | Anatomical elbows, 3D RANSAC floor fusion, hip `0.40`, distant `z_lr`, Stage-C hand guards + wrist despike, moving-cam dolly flight, cropped-leg guard, 69× `shoe_flow` + CUDA multi-video fix | **82.44 / 31.27 / 0.79°** | **84.59 / 41.78** | **197.00 / 101.12** | **185.26 / 1.58°** | **9.26 / 229.8** |
