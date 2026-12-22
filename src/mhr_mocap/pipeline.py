"""End-to-end cached pipeline: video -> perception -> differentiable MHR optimization -> ExMR-compatible outputs."""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from mhr_mocap.assets import Assets
from mhr_mocap.camera import (
    anchor_rotations_to_scene_gravity,
    detect_background_pixel_shake,
    estimate_camera_rotations_masked,
    estimate_K,
    estimate_visual_roll_from_verticals,
)
from mhr_mocap.export import resample_motion, save_amass, save_bvh, save_results
from mhr_mocap.ground import compute_shoe_optical_flow
from mhr_mocap.keypoints import Sapiens2Detector70, hand_boxes_from_mhr70
from mhr_mocap.mapping import (
    JOINT_NAMES_76,
    extract_76_joints,
    extract_canonical_smplx_params,
    project_joints_2d,
)
from mhr_mocap.mhr_model import MHRBodyModel
from mhr_mocap.optimizer import OptimizerConfig, optimize_sequence
from mhr_mocap.sam3db import BatchedSAM3DBody
from mhr_mocap.scene_calib import estimate_scene_calibration
from mhr_mocap.tracker import PersonTracker
from mhr_mocap.video import cut_or_resample, extract_frames, probe_video
from mhr_mocap.world import compute_world_transform

log = logging.getLogger("mhr_mocap")


@dataclass
class Options:
    mode: str = "accurate"  # "fast", "balanced", "accurate"
    detector: str | None = None  # override: "yolo11m" or "yolo11x"
    sapiens2_resolution: str | None = None  # override: "448x336", "576x432", "1024x768"
    flip_tta: bool | None = None  # override Sapiens2 Flip-TTA
    use_hand_decoder: bool | None = None  # override SAM 3D Body dedicated hand decoder
    static_cam: bool = False  # True for tripod / wall-locked cameras (zero-drift world frame)
    snap_to_ground: bool = False  # optional gentle vertical snap on static/long clips
    start: float | None = None
    end: float | None = None
    f_mm: float | None = None  # known 35mm-equivalent focal length (else auto-estimated via MoGe-2 or ~43mm)
    auto_fov: bool = True  # automatically estimate focal length via MoGe-2 when f_mm is None
    scene_calib: bool = True  # estimate person-masked floor normal via MoGe-2 for world-gravity calibration
    fps30: bool = False
    export_fps: float | None = None
    smoothing: str = "global"  # kept for ExMR CLI compatibility (handled directly by optimizer)
    render: bool = True
    keep_frames: bool = False
    device: str = "cuda"
    # Optional precomputed person bounding boxes (T, 4) to bypass YOLO (e.g. for exact benchmarks)
    boxes_override: np.ndarray | None = None

    def resolved(self) -> dict:
        presets = {
            "fast": dict(detector="yolo11m", sapiens2_resolution="576x432", flip_tta=False, use_hand_decoder=False, iters1=70, iters2=80),
            "balanced": dict(detector="yolo11m", sapiens2_resolution="1024x768", flip_tta=False, use_hand_decoder=True, iters1=95, iters2=110),
            "accurate": dict(detector="yolo11x", sapiens2_resolution="1024x768", flip_tta=True, use_hand_decoder=True, iters1=110, iters2=130),
        }
        if self.mode not in presets:
            raise ValueError(f"mode must be one of {list(presets)}")
        p = dict(presets[self.mode])
        if self.detector is not None:
            p["detector"] = self.detector
        if self.sapiens2_resolution is not None:
            p["sapiens2_resolution"] = self.sapiens2_resolution
        if self.flip_tta is not None:
            p["flip_tta"] = self.flip_tta
        if self.use_hand_decoder is not None:
            p["use_hand_decoder"] = self.use_hand_decoder
        return p


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cache_load(path: Path, settings: dict):
    if not path.is_file():
        return None
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj.get("settings") == settings:
        return obj["value"]
    return None


def _cache_save(path: Path, settings: dict, value) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save({"settings": settings, "value": value}, tmp)
    os.replace(tmp, path)


def run_video(
    video_path: Path | str,
    output_dir: Path | str,
    options: Options | None = None,
    assets: Assets | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict:
    """Reconstruct accurate 3D human body, foot, and hand motion from a monocular video.

    Writes ExMR-compatible outputs to output_dir:
      - results.npz, results.pt
      - <name>.bvh, <name>_amass.npz
      - <name>_incam.mp4, <name>_global.mp4, <name>_incam_global.mp4 (when render=True)
      - run.json
    """
    t_start = time.perf_counter()
    options = options or Options()
    assets = assets or Assets()
    cfg = options.resolved()
    assets.check(detector=cfg["detector"], pose_backend="sapiens2")

    video_path = Path(video_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    work_video = video_path
    cut_path = None
    if options.start is not None or options.end is not None:
        meta = probe_video(video_path)
        resample_fps = 30.0 if (options.fps30 and abs(meta["fps"] - 30.0) >= 0.5) else None
        cut_path = output_dir / f"{stem}_segment.mp4"
        work_video = cut_or_resample(video_path, cut_path, options.start, options.end, fps=resample_fps)
    elif options.fps30:
        meta = probe_video(video_path)
        if abs(meta["fps"] - 30.0) >= 0.5:
            cut_path = output_dir / f"{stem}_30fps.mp4"
            work_video = cut_or_resample(video_path, cut_path, fps=30.0)

    def _report(stage: str, pct: float) -> None:
        if progress_cb is not None:
            try:
                progress_cb(stage, float(pct))
            except Exception:
                pass

    _report("extract_frames", 0.05)
    frame_dir = output_dir / "frames"
    T, W, H, fps = extract_frames(work_video, frame_dir)
    log.info("Video %s: %d frames, %dx%d @ %.2f fps", video_path.name, T, W, H, fps)

    base_sig = {"video": str(work_video), "T": T, "W": W, "H": H}

    # 1. Person tracking
    _report("tracking", 0.12)
    if options.boxes_override is not None:
        boxes = np.asarray(options.boxes_override, dtype=np.float32)
        assert boxes.shape == (T, 4), f"boxes_override shape {boxes.shape} != ({T}, 4)"
    else:
        tr_sig = {**base_sig, "detector": cfg["detector"]}
        boxes = _cache_load(cache / "tracks.pt", tr_sig)
        if boxes is None:
            tracker = PersonTracker(assets.yolo(cfg["detector"]), device=options.device)
            boxes = tracker.track_main_person(frame_dir)
            del tracker
            _free_gpu()
            _cache_save(cache / "tracks.pt", tr_sig, boxes)

    # 2. Automatic scene calibration (MoGe-2 focal length + person-masked floor normal),
    #    visual background verticals, background shake & gravity-anchored masked VO
    _report("scene_calib", 0.22)
    scene_up_cam = None
    scene_up_conf = 0.0
    kf_idxs = np.zeros((0,), dtype=np.int64)
    kf_ups = np.zeros((0, 3), dtype=np.float32)
    kf_confs = np.zeros((0,), dtype=np.float32)
    eff_f_mm = options.f_mm

    if options.scene_calib or (options.f_mm is None and options.auto_fov):
        sc_sig = {**base_sig, "static_cam": options.static_cam, "model": "moge2-vitl-normal"}
        sc_cache = _cache_load(cache / "scene_calib.pt", sc_sig)
        if sc_cache is None:
            sc = estimate_scene_calibration(frame_dir, boxes, fps=fps, static_cam=options.static_cam, device=options.device)
            sc_cache = {
                "f_px": sc.f_px,
                "f_mm": sc.f_mm,
                "up_cam": sc.up_cam,
                "up_conf": sc.up_conf,
                "kf_idxs": sc.kf_idxs,
                "kf_ups": sc.kf_ups,
                "kf_confs": sc.kf_confs,
            }
            _cache_save(cache / "scene_calib.pt", sc_sig, sc_cache)
        if options.scene_calib:
            scene_up_cam = sc_cache["up_cam"]
            scene_up_conf = float(sc_cache["up_conf"])
            kf_idxs = sc_cache["kf_idxs"]
            kf_ups = sc_cache["kf_ups"]
            kf_confs = sc_cache["kf_confs"]
        if eff_f_mm is None and options.auto_fov and sc_cache["f_mm"] is not None:
            eff_f_mm = float(sc_cache["f_mm"])
            log.info("Auto-calibrated focal length via MoGe-2: f_mm=%.2f mm (%.1f px)", eff_f_mm, sc_cache["f_px"])

    K0 = estimate_K(W, H, eff_f_mm)
    K_fullimg = np.repeat(K0[None], T, axis=0)

    f_key = round(float(eff_f_mm), 2) if eff_f_mm is not None else None
    cam_sig = {**base_sig, "static_cam": options.static_cam, "f_mm": f_key}
    cam_cache = _cache_load(cache / "camera.pt", cam_sig)
    if cam_cache is None:
        v_roll, v_conf = estimate_visual_roll_from_verticals(frame_dir, boxes)
        cam_shake = detect_background_pixel_shake(frame_dir, boxes)
        R_w2c = None if options.static_cam else estimate_camera_rotations_masked(frame_dir, boxes, K0)
        cam_cache = {"visual_roll": v_roll, "visual_conf": v_conf, "cam_shake": cam_shake, "R_w2c": R_w2c}
        _cache_save(cache / "camera.pt", cam_sig, cam_cache)
    visual_roll = cam_cache["visual_roll"]
    visual_conf = cam_cache["visual_conf"]
    cam_shake = cam_cache["cam_shake"]
    R_w2c = cam_cache["R_w2c"]
    if R_w2c is not None and options.scene_calib and len(kf_idxs) >= 2:
        R_w2c = anchor_rotations_to_scene_gravity(R_w2c, kf_idxs, kf_ups, kf_confs)

    # 3. Full-resolution 70-keypoint Sapiens2-1B (+ Flip-TTA uncertainty)
    _report("keypoints", 0.35)
    kp_sig = {**base_sig, "res": cfg["sapiens2_resolution"], "flip_tta": cfg["flip_tta"], "has_ov": options.boxes_override is not None}
    kp_cache = _cache_load(cache / "keypoints70.pt", kp_sig)
    if kp_cache is None:
        det = Sapiens2Detector70(
            assets.sapiens2,
            resolution=cfg["sapiens2_resolution"],
            flip_tta=cfg["flip_tta"],
            device=options.device,
            sam3db_repo=assets.sam3db_repo,
        )
        kp_cache = det(frame_dir, boxes)
        del det
        _free_gpu()
        _cache_save(cache / "keypoints70.pt", kp_sig, kp_cache)
    kp2d_70 = kp_cache["kp2d"]  # (T, 70, 3)
    flip_err = kp_cache["flip_err"]  # (T, 70)

    # 4. Batched SAM 3D Body (body + dedicated high-res hand decoders)
    _report("sam3db", 0.50)
    f_tag = f"f{eff_f_mm:.1f}" if eff_f_mm is not None else "fdef"
    sam_sig = {**base_sig, "f_mm": f_key, "hands": cfg["use_hand_decoder"], "has_ov": options.boxes_override is not None}
    sam_cache_path = cache / f"sam3db_{f_tag}.pt"
    sam_init = _cache_load(sam_cache_path, sam_sig)
    if sam_init is None and sam_cache_path.is_file():
        # Match legacy unrounded float f_mm caches within 0.02 mm
        raw_obj = torch.load(sam_cache_path, map_location="cpu", weights_only=False)
        s0 = raw_obj.get("settings", {})
        if (
            all(s0.get(k) == sam_sig[k] for k in ("video", "T", "W", "H", "hands", "has_ov"))
            and (
                (s0.get("f_mm") is None and f_key is None)
                or (s0.get("f_mm") is not None and f_key is not None and abs(float(s0["f_mm"]) - f_key) < 0.02)
            )
        ):
            sam_init = raw_obj["value"]
    if sam_init is None:
        # Backward-compat check for legacy single sam3db.pt
        sam_init = _cache_load(cache / "sam3db.pt", sam_sig)
    if sam_init is None:
        hboxes = hand_boxes_from_mhr70(kp2d_70)
        sam = BatchedSAM3DBody(
            assets.sam_3d_body,
            sam3db_repo=assets.sam3db_repo,
            device=options.device,
            use_hand_decoder=cfg["use_hand_decoder"],
        )
        sam_init = sam(frame_dir, boxes, K_fullimg, hand_boxes_2d=hboxes)
        del sam
        _free_gpu()
        _cache_save(sam_cache_path, sam_sig, sam_init)
    elif not sam_cache_path.is_file():
        _cache_save(sam_cache_path, sam_sig, sam_init)

    # 5. Forward-backward shoe optical flow (background-compensated)
    _report("optical_flow", 0.64)
    flow_sig = {**base_sig, "static_cam": options.static_cam, "res": cfg["sapiens2_resolution"], "flip_tta": cfg["flip_tta"]}
    flow_cache = _cache_load(cache / "shoe_flow.pt", flow_sig)
    if flow_cache is None:
        sf_px, sf_ok = compute_shoe_optical_flow(frame_dir, kp2d_70, boxes, cam_shake_px=cam_shake, static_cam=options.static_cam)
        flow_cache = {"flow_px": sf_px, "valid": sf_ok}
        _cache_save(cache / "shoe_flow.pt", flow_sig, flow_cache)
    shoe_flow_px = flow_cache["flow_px"]
    shoe_flow_valid = flow_cache["valid"]

    # 6. Differentiable whole-sequence MHR bundle adjustment (GPU, lightweight MHRBodyModel only!)
    _report("optimizing", 0.72)
    mhr = MHRBodyModel(assets.sam_3d_body, sam3db_repo=assets.sam3db_repo, device=options.device)
    opt_cfg = OptimizerConfig(
        iters_stage1=cfg["iters1"],
        iters_stage2=cfg["iters2"],
        static_cam=options.static_cam,
        smooth_incam_s=0.0 if options.smoothing == "none" else (0.030 if options.smoothing == "both" else 0.016),
        smooth_global_s=0.0 if options.smoothing == "none" else (0.044 if options.smoothing == "both" else 0.040),
    )
    opt_params, floor_cal, contacts = optimize_sequence(
        mhr_model=mhr,
        sam_init=sam_init,
        kp2d_mhr70=kp2d_70,
        flip_err=flip_err,
        boxes=boxes,
        K_fullimg=K_fullimg,
        fps=fps,
        cfg=opt_cfg,
        R_w2c=R_w2c,
        visual_roll_rad=visual_roll,
        visual_roll_conf=visual_conf,
        shoe_flow_px=shoe_flow_px,
        shoe_flow_valid=shoe_flow_valid,
        scene_up_cam=scene_up_cam,
        scene_up_conf=scene_up_conf,
    )

    # 7. World-frame grounding & exact 76-joint + 55-joint ExMR-compatible mapping
    ls_idx = mhr.left_sole_verts.cpu().numpy()
    rs_idx = mhr.right_sole_verts.cpu().numpy()
    jc_gl_src = opt_params["jcoords_cam_smooth"]
    kp_gl_src = opt_params["kps70_cam_smooth"]
    jr_gl_src = opt_params["jrots_native_smooth"]
    v_gl_src = opt_params["verts_cam_smooth"]

    wxf = compute_world_transform(
        jcoords_cam=jc_gl_src,
        verts_cam=v_gl_src,
        left_sole_idx=ls_idx,
        right_sole_idx=rs_idx,
        floor_cal=floor_cal,
        contacts=contacts,
        static_cam=options.static_cam,
        R_w2c=R_w2c,
        snap_to_ground=options.snap_to_ground,
        fps=fps,
    )

    # Apply exact world transform to smooth world-branch joints, keypoints, and mesh vertices
    jcoords_world = np.einsum("tij,tkj->tki", wxf.R_c2w, jc_gl_src) + wxf.t_c2w[:, None, :]
    kps70_world = np.einsum("tij,tkj->tki", wxf.R_c2w, kp_gl_src) + wxf.t_c2w[:, None, :]
    verts_world = np.einsum("tij,tvj->tvi", wxf.R_c2w, v_gl_src) + wxf.t_c2w[:, None, :]

    joints_incam = extract_76_joints(opt_params["jcoords_cam"], opt_params["kps70_cam"], mhr.joint_names)
    joints_global = extract_76_joints(jcoords_world, kps70_world, mhr.joint_names)
    joints_2d = project_joints_2d(joints_incam, K_fullimg)

    # Rest pose in native Y-up frame for canonical joint rotations & BVH rest offsets
    rest = mhr.rest_pose(torch.from_numpy(opt_params["scale"]), torch.from_numpy(opt_params["shape"]))
    rest_jcoords = rest["jcoords"][0].cpu().numpy()
    rest_kps70 = rest["kps70"][0].cpu().numpy()
    rest_jrots = rest["jrots_native"][0].cpu().numpy()
    rest_joints_76 = extract_76_joints(rest_jcoords[None], rest_kps70[None], mhr.joint_names)[0]

    smplx_incam, _ = extract_canonical_smplx_params(
        jrots_native=opt_params["jrots_native"],
        rest_jrots_native=rest_jrots,
        jcoords_cam=opt_params["jcoords_cam"],
        jcoords_world=jcoords_world,
        rest_jcoords_native=rest_jcoords,
        R_c2w=wxf.R_c2w,
        mhr_joint_names=mhr.joint_names,
        shape_mhr=opt_params["shape"],
    )
    _, smplx_global = extract_canonical_smplx_params(
        jrots_native=jr_gl_src,
        rest_jrots_native=rest_jrots,
        jcoords_cam=jc_gl_src,
        jcoords_world=jcoords_world,
        rest_jcoords_native=rest_jcoords,
        R_c2w=wxf.R_c2w,
        mhr_joint_names=mhr.joint_names,
        shape_mhr=opt_params["shape"],
    )

    # Measure final 2D reprojection residual against Sapiens2-1B (diagnostic)
    reproj_70 = project_joints_2d(opt_params["kps70_cam"], K_fullimg)
    conf_mask = kp2d_70[:, :21, 2] > 0.35
    reproj_err_px = float(np.linalg.norm(reproj_70[:, :21][conf_mask] - kp2d_70[:, :21, :2][conf_mask], axis=-1).mean()) if conf_mask.any() else 0.0

    results = {
        # Exact ExMR-compatible keys
        "smplx_incam": smplx_incam,
        "smplx_global": smplx_global,
        "static_conf_logits": contacts.static_conf_logits,
        "foot_contact": contacts.foot_contact,
        "K_fullimg": K_fullimg,
        "bbx_xyxy": boxes,
        "fps": float(fps),
        "joints_incam": joints_incam,
        "joints_global": joints_global,
        "joints_2d": joints_2d,
        "joint_names": list(JOINT_NAMES_76),
        # Rich native MHR + physical grounding extras
        "foot_state": contacts.foot_state,  # (T, 2) uint8: 0=air, 1=planted, 2=sliding
        "foot_part_contact": contacts.part_contact,  # (T, 2, 2) bool: [heel, forefoot]
        "is_flight": contacts.is_flight,  # (T,) bool
        "floor_up_cam": floor_cal.up_cam,  # (3,)
        "floor_d_cam": np.float32(floor_cal.floor_d),
        "R_c2w": wxf.R_c2w,  # (T, 3, 3)
        "t_c2w": wxf.t_c2w,  # (T, 3)
        "mhr_global_rot": opt_params["global_rot"],
        "mhr_body_pose": opt_params["body_pose"],
        "mhr_hand_pose": opt_params["hand"],
        "mhr_scale": opt_params["scale"],
        "mhr_shape": opt_params["shape"],
        "mhr_cam_t": opt_params["cam_t"],
        "kp2d_sapiens70": kp2d_70,
        "kp2d_flip_err": flip_err,
    }

    _report("exporting", 0.88)
    save_results(results, output_dir)

    # Export BVH and AMASS (at export_fps if requested)
    export_motion, export_fps = smplx_global, fps
    if options.export_fps is not None:
        export_motion = resample_motion(smplx_global, fps, options.export_fps)
        export_fps = float(options.export_fps)

    save_amass(export_motion, export_fps, output_dir / f"{stem}_amass.npz", rest_joints_76[0])
    save_bvh(export_motion, export_fps, output_dir / f"{stem}.bvh", rest_joints_76)

    if options.render:
        _report("rendering", 0.92)
        from mhr_mocap.render import render_videos

        render_videos(
            frame_dir=frame_dir,
            verts_cam=opt_params["verts_cam"],
            verts_world=verts_world,
            faces=mhr.faces,
            K=K0,
            fps=fps,
            output_dir=output_dir,
            stem=stem,
        )

    del mhr
    _free_gpu()

    if not options.keep_frames:
        shutil.rmtree(frame_dir, ignore_errors=True)
        if cut_path is not None and cut_path.is_file():
            cut_path.unlink()

    elapsed = time.perf_counter() - t_start
    run_info = {
        "backend": "mhr-mocap (MHR + SAM 3D Body + Sapiens2-1B + Differentiable Sequence BA)",
        "video": str(video_path),
        "frames": T,
        "size": [W, H],
        "fps": fps,
        "export_fps": export_fps,
        "options": {k: v for k, v in asdict(options).items() if k != "boxes_override"},
        "resolved": cfg,
        "diagnostics": {
            "elapsed_s": round(elapsed, 2),
            "eff_f_mm": round(eff_f_mm, 2) if eff_f_mm is not None else 43.27,
            "scene_up_conf": round(scene_up_conf, 3),
            "reproj_err_body21_px": round(reproj_err_px, 2),
            "floor_residual_mm": round(floor_cal.plane_residual_m * 1000.0, 2),
            "foot_contact_fraction": [round(float(x), 3) for x in contacts.foot_contact.mean(axis=0)],
            "foot_planted_fraction": [round(float(x), 3) for x in (contacts.foot_state == 1).mean(axis=0)],
            "foot_sliding_fraction": [round(float(x), 3) for x in (contacts.foot_state == 2).mean(axis=0)],
            "flight_frames": int(contacts.is_flight.sum()),
        },
    }
    run_tmp = output_dir / "run.tmp.json"
    run_tmp.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    os.replace(run_tmp, output_dir / "run.json")
    _report("completed", 1.0)
    return results
