# Changelog

All notable changes to `mhr-mocap` are documented here.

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
