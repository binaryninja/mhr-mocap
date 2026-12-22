# Third-Party Components & Model Licenses

The `mhr-mocap` orchestration, optimization, floor calibration, contact physics, world grounding, CLI, and FastAPI job server code in this repository is licensed under the **Apache License 2.0** (`LICENSE`).

Upstream models, checkpoints, and vendored libraries retain their respective licenses. Users are responsible for complying with the license terms of each model they download or deploy:

| Component | Upstream Source | License | Notes |
|---|---|---|---|
| **MoGe-2 (`moge`, `utils3d`)** | [microsoft/MoGe](https://github.com/microsoft/MoGe) · [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) | **MIT License** | Vendored in `src/mhr_mocap/third_party/moge_pkg/` with original license files intact |
| **MHR (Momentum Human Rig)** | Meta AI (`mhr_model.pt`) | **Apache-2.0** | Zero SMPL-X or MANO registration files required |
| **SAM 3D Body (DINOv3)** | [facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body) · [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) | **SAM License** (Meta AI) | Gated HuggingFace download; requires HuggingFace access approval & login |
| **Sapiens2-1B Pose** | [facebookresearch/sapiens2](https://github.com/facebookresearch/sapiens2) · [`facebook/sapiens2-pose-1b`](https://huggingface.co/facebook/sapiens2-pose-1b) | **Creative Commons / Sapiens License** (Meta AI) | Full 70-keypoint 2D pose estimator |
| **YOLO11 (`ultralytics`)** | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** (or Ultralytics Enterprise License) | Used for person tracking (`PersonTracker`); can be bypassed via `Options(boxes_override=...)` |
| **pycolmap** | [colmap/colmap](https://github.com/colmap/colmap) | **BSD-3-Clause** | Used for person-masked essential-matrix visual odometry |
| **nvdiffrast** (optional) | [NVlabs/nvdiffrast](https://github.com/NVlabs/nvdiffrast) | **NVIDIA Source Code License (Non-Commercial)** | Optional; only imported when `render=True` |
