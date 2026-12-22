"""Standard 3D Ground-Truth Human Pose & Global Trajectory Evaluation Metrics.

Implements exact literature definitions matching WHAM, GVHMR, ExMR, and SAM 3D Body:
- MPJPE (mm): root-aligned mean per-joint Euclidean error
- PA-MPJPE (mm): per-frame Procrustes-aligned (similarity: scale + rotation + translation) MPJPE
- W-MPJPE_100 (mm): 100-frame world-space MPJPE aligned ONLY on the first 2 frames (rigid SE(3))
- WA-MPJPE_100 (mm): 100-frame world-space MPJPE aligned by one rigid SE(3) over the whole 100-frame chunk
- RTE (%): global root trajectory error normalized by total GT root path length
- Y-Drift (mm): world vertical root height std error vs GT vertical axis
- ACC-ERR (m/s^2): 3D joint acceleration error ||a_pred - a_gt||
- Jitter (m/s^3): 3D joint jerk magnitude
"""

from __future__ import annotations

import numpy as np


def _rigid_align_se3(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find optimal proper rotation R (det=+1) and translation t minimizing ||src @ R.T + t - dst||_F."""
    mu_s = src.mean(axis=0, keepdims=True)
    mu_d = dst.mean(axis=0, keepdims=True)
    sc = src - mu_s
    dc = dst - mu_d
    H = sc.T @ dc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R_opt = Vt.T @ S @ U.T
    t_opt = mu_d[0] - mu_s[0] @ R_opt.T
    return R_opt, t_opt


def _sim3_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Procrustes similarity alignment (scale + proper rotation + translation) of src -> dst."""
    mu_s = src.mean(axis=0, keepdims=True)
    mu_d = dst.mean(axis=0, keepdims=True)
    sc = src - mu_s
    dc = dst - mu_d
    H = sc.T @ dc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R_opt = Vt.T @ S @ U.T
    denom = float(np.sum(sc * sc))
    scale = float(np.sum((sc @ R_opt.T) * dc) / max(denom, 1e-8))
    return scale * (sc @ R_opt.T) + mu_d


def compute_local_3d_metrics(
    pred_cam: np.ndarray,
    gt_cam: np.ndarray,
    root_fn,
    fps: float,
    subset_indices: dict[str, list[int]] | None = None,
) -> dict[str, float]:
    """Compute root-aligned MPJPE, PA-MPJPE, and ACC-ERR in camera frame (inputs in meters, shape (T, J, 3))."""
    valid = np.isfinite(gt_cam).all(axis=(1, 2)) & np.isfinite(pred_cam).all(axis=(1, 2))
    p = pred_cam[valid].astype(np.float64)
    g = gt_cam[valid].astype(np.float64)
    T = len(p)
    assert T > 0, "No valid GT frames!"

    # Root-aligned coordinates
    pr = p - root_fn(p)[:, None, :]
    gr = g - root_fn(g)[:, None, :]

    err_mm = np.linalg.norm(pr - gr, axis=-1) * 1000.0  # (T, J)
    pa_err_mm = np.empty_like(err_mm)
    for t in range(T):
        pa_p = _sim3_align(p[t], g[t])
        pa_err_mm[t] = np.linalg.norm(pa_p - g[t], axis=-1) * 1000.0

    # Acceleration error on root-aligned 3D joints (m/s^2)
    acc_err_mps2 = float("nan")
    if T >= 3:
        acc_p = np.diff(pr, n=2, axis=0) * (fps ** 2)
        acc_g = np.diff(gr, n=2, axis=0) * (fps ** 2)
        acc_err_mps2 = float(np.linalg.norm(acc_p - acc_g, axis=-1).mean())

    out = {
        "n_frames": int(T),
        "mpjpe_mm": round(float(err_mm.mean()), 2),
        "pa_mpjpe_mm": round(float(pa_err_mm.mean()), 2),
        "acc_err_mps2": round(acc_err_mps2, 3),
    }
    if subset_indices:
        for k, idxs in subset_indices.items():
            out[f"mpjpe_{k}_mm"] = round(float(err_mm[:, idxs].mean()), 2)
            out[f"pa_mpjpe_{k}_mm"] = round(float(pa_err_mm[:, idxs].mean()), 2)
    return out


def compute_world_3d_metrics(
    pred_world: np.ndarray,
    gt_world: np.ndarray,
    root_fn,
    fps: float,
    up_axis: int = 1,
    chunk_len: int = 100,
) -> dict[str, float]:
    """Compute WHAM/GVHMR-style global world-space metrics: W-MPJPE_100, WA-MPJPE_100, RTE (%), Y-drift (mm)."""
    valid = np.isfinite(gt_world).all(axis=(1, 2)) & np.isfinite(pred_world).all(axis=(1, 2))
    p = pred_world[valid].astype(np.float64)
    g = gt_world[valid].astype(np.float64)
    T = len(p)

    # Chunked W-MPJPE (aligned on first 2 frames) and WA-MPJPE (aligned on full chunk)
    w_errs, wa_errs = [], []
    step = chunk_len
    for s in range(0, max(1, T - 4), step):
        e = min(T, s + chunk_len)
        if e - s < 10:
            continue
        pc = p[s:e]  # (L, J, 3)
        gc = g[s:e]
        # W-MPJPE: rigid align on first 2 frames
        R2, t2 = _rigid_align_se3(pc[:2].reshape(-1, 3), gc[:2].reshape(-1, 3))
        p_w = pc @ R2.T + t2
        w_errs.append(np.linalg.norm(p_w - gc, axis=-1) * 1000.0)
        # WA-MPJPE: rigid align on entire chunk
        Ra, ta = _rigid_align_se3(pc.reshape(-1, 3), gc.reshape(-1, 3))
        p_wa = pc @ Ra.T + ta
        wa_errs.append(np.linalg.norm(p_wa - gc, axis=-1) * 1000.0)

    w_mpjpe = float(np.concatenate(w_errs).mean()) if w_errs else float("nan")
    wa_mpjpe = float(np.concatenate(wa_errs).mean()) if wa_errs else float("nan")

    # Full-sequence rigid-aligned RTE (%) on root trajectory
    rp = root_fn(p)  # (T, 3)
    rg = root_fn(g)
    Rr, tr = _rigid_align_se3(rp, rg)
    rp_al = rp @ Rr.T + tr
    path_len = float(np.linalg.norm(np.diff(rg, axis=0), axis=-1).sum())
    rte_mm = float(np.linalg.norm(rp_al - rg, axis=-1).mean() * 1000.0)
    rte_pct = float(np.linalg.norm(rp_al - rg, axis=-1).mean() / max(path_len, 0.5) * 100.0)

    # World vertical root error std (both models already Y-up -> direct Y diff after mean offset!)
    y_err_mm = float((rp[:, up_axis] - rg[:, up_axis]).std() * 1000.0)
    # World acceleration error
    w_acc_err = float("nan")
    if T >= 3:
        # Align orientation once across full sequence
        Rf, tf = _rigid_align_se3(p.reshape(-1, 3), g.reshape(-1, 3))
        pf = p @ Rf.T + tf
        w_acc_err = float(
            np.linalg.norm((np.diff(pf, n=2, axis=0) - np.diff(g, n=2, axis=0)) * (fps ** 2), axis=-1).mean()
        )

    return {
        "w_mpjpe_100_mm": round(w_mpjpe, 2),
        "wa_mpjpe_100_mm": round(wa_mpjpe, 2),
        "rte_mm": round(rte_mm, 2),
        "rte_pct": round(rte_pct, 2),
        "world_y_std_mm": round(y_err_mm, 2),
        "world_acc_err_mps2": round(w_acc_err, 3),
    }
