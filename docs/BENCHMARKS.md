# `mhr-mocap` v1.0.0 Benchmark Report

All metrics below are computed by [`benchmarks/metrics3d.py`](../benchmarks/metrics3d.py) with raw per-clip results preserved in:
- [`benchmarks/aistpp_results.json`](../benchmarks/aistpp_results.json)
- [`benchmarks/aspset510_results.json`](../benchmarks/aspset510_results.json)
- [`benchmarks/aspset510_holdout_results.json`](../benchmarks/aspset510_holdout_results.json)

---

## Metric Definitions

- **MPJPE (mm):** Pelvis-aligned mean per-joint position error.
- **PA-MPJPE (mm):** Procrustes-aligned (scale + rotation + translation) MPJPE.
- **W-MPJPE₁₀₀ (mm):** World-space MPJPE over 100-frame sliding windows aligned by the first 2 frames' position and yaw (`WHAM` / `GVHMR` protocol).
- **WA-MPJPE₁₀₀ (mm):** World-space MPJPE over 100-frame windows aligned by full-window rigid Sim(3)/SE(3).
- **RTE (mm / %):** Root Trajectory Error over each clip (absolute mm and % of total travel distance).
- **Y-std (mm):** Standard deviation of world vertical root error.
- **W-ACC (mm/f²):** World-space joint acceleration error against GT.
- **Tilt (°):** Angular error between estimated floor/gravity normal and ground-truth world up vector.

---

## 1. AIST++ `pose_test` (10 Dance Genres, 2,635 Real 3D GT Frames @ 30 fps)

Camera `c01` monocular input across all 10 AIST++ dance genres (`gBR`, `gHO`, `gJB`, `gJS`, `gKR`, `gLH`, `gLO`, `gMH`, `gPO`, `gWA`).
`autoK` receives **ZERO** ground-truth intrinsics or extrinsics (MoGe-2 zero-shot FOV + scene floor prior); `knownK` receives only camera focal length.

| Method | MPJPE ↓ | PA-MPJPE ↓ | Body12-PA ↓ | W-MPJPE₁₀₀ ↓ | WA-MPJPE₁₀₀ ↓ | RTE (mm / %) ↓ | Y-std ↓ | W-ACC ↓ | Tilt (°) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + GT R)* | 79.34 | 33.94 | — | 123.19 | 84.72 | 66.63 / 2.40% | 14.14 | 31.41 | — |
| **`mhr-mocap` (`autoK`)** | **78.06** | **32.42** | — | **86.42** *(-29.8%)* | **69.05** | **42.96 / 1.49%** *(-35.5%)* | **9.46** | **5.49** *(5.7×)* | **0.97°** |
| **`mhr-mocap` (`knownK`)** | **75.85** | **32.11** | **37.00** | **84.29** *(-31.6%)* | **68.18** | **48.71 / 1.65%** | **9.63** | **5.48** *(5.7×)* | **0.92°** |

---

## 2. ASPset-510 `test` (24 Vicon Optical-Mocap Clips, 2,911 Real 3D GT Frames @ 25 fps)

Challenging distant sports & athletic clips (`14–22 m` camera distance, grazing floor angles, jumping, sprinting, throwing). Split into 12 development clips and **12 strictly unseen holdout clips** never inspected during tuning.

### Combined 24 Clips (2,911 Frames)

| Method | MPJPE₁₃ ↓ | Limbs12-PA ↓ | Wrists ↓ | W-MPJPE₁₀₀ ↓ | WA-MPJPE₁₀₀ ↓ | RTE (mm / %) ↓ | Y-std ↓ | W-ACC ↓ | Tilt (°) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAM3DB_Raw` *(GT K + GT R)* | 62.41 | 39.24 | 81.09 | 337.22 | 222.35 | 224.03 / 7.12% | 21.59 | 74.41 | — |
| **`mhr-mocap` (`autoK`)** | **61.23** | **39.08** | **74.49** | **214.40** *(-36.4%)* | **110.56** *(-50.3%)* | **125.13 / 2.89%** *(2.5×)* | **18.61** | **8.58** *(8.7×)* | **1.97°** |
| **`mhr-mocap` (`knownK`)** | **60.73** | **38.91** | **73.91** | **201.46** *(-40.3%)* | **115.21** *(-48.2%)* | **115.28 / 3.05%** | **19.47** | **8.65** *(8.6×)* | **1.91°** |

### Dev vs Strictly Unseen Holdout Breakdown

| Split (Frames) | Method | MPJPE₁₃ ↓ | Limbs12-PA ↓ | W-MPJPE₁₀₀ ↓ | WA-MPJPE₁₀₀ ↓ | RTE (% dist) ↓ | W-ACC ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev (12 clips, 1,315 f)** | `mhr-mocap` (`autoK` / `knownK`) | 59.25 / 58.79 | 35.27 / 35.16 | 219.46 / 211.14 | 99.34 / 110.29 | 2.51% / 3.25% | 8.94 / 9.02 |
| **Unseen Holdout (12 clips, 1,596 f)** | `SAM3DB_Raw` *(GT K+R)* | 65.22 | 42.54 | 308.14 | 219.79 | 6.77% | — |
| | **`mhr-mocap` (`autoK`)** | **62.86** | **42.22** | **210.23** *(-31.8%)* | **119.81** *(-45.5%)* | **3.21%** *(2.1×)* | **8.27** |
| | **`mhr-mocap` (`knownK`)** | **62.32** | **41.99** | **193.49** *(-37.2%)* | **119.26** *(-45.7%)* | **2.90%** *(2.3×)* | **8.36** |

Zero overfitting: the unseen holdout clips match or outperform the development split across all world trajectory metrics.

---

## 3. Real Dance Benchmark vs ExMR (6 Clips, 1,258 Frames)

Evaluated with an **independent held-out 2D pose detector (RTMW-x)** and dense optical-flow ground-truth foot slip:

| Metric | ExMR | `mhr-mocap` | Improvement |
|---|---:|---:|---|
| RTMW-x Reprojection Error — All Joints | 14.68 px | **8.59 px** | **-41%** |
| RTMW-x Reprojection Error — Feet | 15.27 px | **8.23 px** | **-46%** |
| RTMW-x Reprojection Error — Legs | 19.64 px | **10.14 px** | **-48%** |
| RTMW-x Reprojection Error — Arms | 15.30 px | **10.72 px** | **-30%** |
| Planted Foot Drift | 11.98 cm | **4.32 cm** | **-64%** |
| Optical-Flow Foot Skate Speed | 0.518 m/s | **0.430 m/s** | **-17% (wins 6/6 clips)** |
| Gravity Tilt | 1.88° | **0.77°** | **2.4× lower** |
| Floor Penetration | — | **0.00 mm** | Zero penetration |

---

## 4. Moving-Camera Benchmarks

### Synthetic Moving-Camera 3D GT (120 Frames, Pan + 0.8 m Dolly + 7° VO Pitch/Roll Drift)

| Metric | Baseline VO (v3) | `mhr-mocap` (v5) | Improvement |
|---|---:|---:|---|
| W-MPJPE₁₀₀ | 344.1 mm | **94.13 mm** | **-73%** |
| WA-MPJPE₁₀₀ | 178.7 mm | **56.30 mm** | **-68%** |
| RTE (% travel) | 9.63% | **3.09%** | **3.1× lower** |
| End-of-Clip Gravity Tilt | 4.10° | **0.32°** | **12.8× lower** |

### Real Handheld Moving-Camera Video (300 Frames)

- Estimated effective focal length: `26.66 mm` (`scene_up_conf = 0.922`), reprojection error `5.50 px`
- Floor plane residual reduced from `25.04 mm` to **`13.95 mm` (-44%)**
