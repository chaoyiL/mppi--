"""整机离线实验入口：MuJoCo 渲染 → CAD 定位 → GT 指标；可选物理抓取。

默认只做定位，不连接设备。运行示例：

    MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim --frames 30 --seed 7
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sl_assembly.cad_grasp.config import CadGraspConfig
from sl_assembly.cad_grasp.finger import load_finger
from sl_assembly.cad_grasp.grasp import build_grasp
from sl_assembly.cad_grasp.localizer import localize
from sl_assembly.cad_grasp.model import load_model
from sl_assembly.cad_grasp.recording import save_frame_npz
from sl_assembly.cad_grasp.target import load_target
from sl_assembly.cad_grasp.types import NoInstanceError

from .constants import (
    ASSETS_DIR,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MODULE_BODY_NAME,
    SCENE_PATH,
    T_BASE_PART_NOMINAL,
    T_WORLD_BASE,
)
from .evaluate import instance_row, pose_error, save_rows, summarize, target_errors
from .hole import save_report as save_hole_report
from .line_laser import LineLaserConfig
from .sensor import render_frame
from .visualize import annotate_overview, render_cell_overview, render_tiles, tile_rows


def _load_cad():
    config_path = ASSETS_DIR / "cad_grasp.json"
    config = CadGraspConfig.from_file(config_path)
    model = load_model(config.model_path)
    target = load_target(config.target_path, model)
    finger = load_finger(config.finger_path)
    return config, model, target, finger


def _ensure_scene(rebuild: bool) -> Path:
    if rebuild or not SCENE_PATH.is_file():
        from .build_scene import build
        build()
    if not SCENE_PATH.is_file():
        raise FileNotFoundError(f"场景不存在：{SCENE_PATH}")
    return SCENE_PATH


def _module_qpos_address(model: mujoco.MjModel) -> tuple[int, int]:
    joint = model.joint("module_free")
    return int(joint.qposadr[0]), int(joint.dofadr[0])


def set_module_pose(model: mujoco.MjModel, data: mujoco.MjData,
                    T_world_part: np.ndarray) -> None:
    """把模块 freejoint 放到给定位姿；世界系，米/弧度。"""
    transform = np.asarray(T_world_part, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("T_world_part 必须为有限 4x4")
    qadr, vadr = _module_qpos_address(model)
    quat = Rotation.from_matrix(transform[:3, :3]).as_quat()  # x,y,z,w
    data.qpos[qadr:qadr + 3] = transform[:3, 3]
    data.qpos[qadr + 3:qadr + 7] = [quat[3], quat[0], quat[1], quat[2]]
    data.qvel[vadr:vadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def module_pose_base(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    body = data.body(MODULE_BODY_NAME)
    T_world = np.eye(4)
    T_world[:3, :3] = body.xmat.reshape(3, 3)
    T_world[:3, 3] = body.xpos
    return np.linalg.inv(T_WORLD_BASE) @ T_world


def _random_base_pose(rng: np.random.Generator,
                      yaw_override: float | None,
                      jitter_m: float) -> tuple[np.ndarray, float, np.ndarray]:
    yaw = float(rng.uniform(0.0, 2.0 * math.pi)) if yaw_override is None else float(yaw_override)
    tx, ty = rng.uniform(-jitter_m, jitter_m, 2)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = T_BASE_PART_NOMINAL[:3, 3] + np.array([tx, ty, 0.0])
    return T, yaw, np.array([tx, ty])


def _row_from_result(row: dict[str, Any], result: Any, T_gt: np.ndarray,
                     target: Any) -> dict[str, Any]:
    row.update(
        selected=result.selected_id,
        accepted=bool(result.selected is not None and result.selected.accepted),
        target_observed=bool(result.target_observed),
        any_target_observed=any(item.target_observed for item in result.instances),
        confidence=float(result.confidence),
    )
    item = result.selected
    top = result.instances[0] if result.instances else None
    if item is not None:
        row.update(instance_row(item, T_gt, target))
        row["candidate_e_n_m"] = row.get("e_n_m")
        row["T_base_part_estimate"] = item.T_base_part
        row["T_base_target_estimate"] = item.T_base_target
        row["T_base_tcp_estimate"] = item.T_base_tcp_grasp
    elif top is not None:
        row.update({f"candidate_{key}": value for key, value in
                    instance_row(top, T_gt, target).items()})
        row["T_base_part_estimate"] = top.T_base_part
        row["T_base_target_estimate"] = top.T_base_target
        row["T_base_tcp_estimate"] = top.T_base_tcp_grasp
    return row


def _save_failure(out: Path, index: int, frame: Any, meta: dict[str, Any],
                  row: dict[str, Any]) -> None:
    save_frame_npz(frame, out / f"frame_{index:03d}.npz")
    arrays = {
        "gid": meta.get("gid", np.full(frame.depth_m.shape, 255, np.uint8)),
        "row": np.asarray(json.dumps(
            row, ensure_ascii=False,
            default=lambda value: value.tolist()
            if isinstance(value, np.ndarray) else str(value))),
    }
    # 线激光调试掩码；理想/高斯帧没有这些键。
    for key in ("_shadow", "_dropout", "_mixed", "_ghost"):
        if key in meta:
            arrays[key.removeprefix("_")] = meta[key]
    np.savez_compressed(out / f"meta_{index:03d}.npz", **arrays)
    cv2.imwrite(str(out / f"rgb_{index:03d}.png"),
                cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mujoco_sim.cad_cell.sim",
        description="UR5 + Hand-E 代理 + 光模块 + 孔的离线 MuJoCo CAD 抓取实验")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--profile", choices=("nominal", "stress"), default="nominal")
    parser.add_argument("--scan-axis", choices=("x", "y"), default="y",
                        help="线激光光条方向：y=逐行扫描（光条沿 x）")
    parser.add_argument("--scan-fill", choices=("linear", "holes"), default="linear",
                        help="线激光 profile 间隙线性补齐或保留空洞")
    parser.add_argument("--laser-side", type=int, choices=(-1, 1), default=-1,
                        help="激光器相对相机的基线方向")
    parser.add_argument("--no-laser-shadow", action="store_true",
                        help="关闭线激光遮挡 raycast（仅用于对比/快速测试）")
    parser.add_argument("--triangulation-angle-deg", type=float, default=25.0,
                        help="相机光轴与激光平面的夹角")
    parser.add_argument("--depth-model", choices=("ideal", "gaussian", "line_laser"),
                        default="ideal")
    parser.add_argument("--jitter-mm", type=float, default=6.0)
    parser.add_argument("--frame-size", type=int, default=FRAME_HEIGHT,
                        help="方形离屏分辨率；默认 1200，D4500 类验证可用 2048/2400")
    parser.add_argument("--yaw-deg", type=float, default=None,
                        help="固定 yaw；省略时每帧均匀随机")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-mode", choices=("first", "all", "failures"),
                        default="first")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--no-contact-sheet", action="store_true")
    parser.add_argument("--sheet-frames", type=int, default=6,
                        help="contact sheet 最多包含的帧数")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        raise ValueError("--frames 必须为正整数")
    if args.jitter_mm < 0:
        raise ValueError("--jitter-mm 必须非负")
    if args.sheet_frames < 0:
        raise ValueError("--sheet-frames 必须非负")
    if args.frame_size < 256:
        raise ValueError("--frame-size 必须 >=256")
    line_laser = None
    if args.depth_model == "line_laser":
        line_laser = LineLaserConfig(
            profile=args.profile, scan_axis=args.scan_axis,
            scan_fill=args.scan_fill, laser_side=args.laser_side,
            triangulation_angle_deg=args.triangulation_angle_deg,
            add_shadow=not args.no_laser_shadow)

    scene_path = _ensure_scene(args.rebuild)
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    # Renderer 的离屏缓冲由 model.vis.global_ 决定；允许不改 scene.xml 做高分辨率消融。
    model.vis.global_.offwidth = args.frame_size
    model.vis.global_.offheight = args.frame_size
    renderer = mujoco.Renderer(model, height=args.frame_size, width=args.frame_size)
    config, cad_model, target, finger = _load_cad()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.out or (Path("runs/cad_cell") / f"{stamp}_seed{args.seed}")
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")
    save_hole_report(out / "hole_report.json")

    rows: list[dict[str, Any]] = []
    sheet_rows: list[list[np.ndarray]] = []
    overview: np.ndarray | None = None
    t0 = time.time()
    try:
        for index in range(args.frames):
            scene_rng = np.random.default_rng(np.random.SeedSequence([args.seed, index, 0]))
            depth_rng = np.random.default_rng(np.random.SeedSequence([args.seed, index, 1]))
            T_base_part, yaw, shift = _random_base_pose(
                scene_rng, None if args.yaw_deg is None else math.radians(args.yaw_deg),
                args.jitter_mm * 1e-3)
            T_world_part = T_WORLD_BASE @ T_base_part
            set_module_pose(model, data, T_world_part)
            T_gt = module_pose_base(model, data)
            gt_plan = build_grasp(T_gt, cad_model, target, finger, config.grasp)
            frame, meta = render_frame(
                model, data, renderer, rng=depth_rng,
                depth_model=args.depth_model, profile=args.profile,
                line_laser=line_laser)
            row: dict[str, Any] = {
                "index": index,
                "seed": args.seed,
                "profile": args.profile,
                "depth_model": args.depth_model,
                "frame_size": args.frame_size,
                "yaw_deg": float(math.degrees(yaw)) % 360.0,
                "yaw_bin": int((math.degrees(yaw) % 360.0) // 45),
                "tx_m": float(shift[0]),
                "ty_m": float(shift[1]),
                "gt_T_base_part": T_gt,
                "gt_T_base_target": gt_plan.T_base_target,
                "gt_T_base_tcp_grasp": gt_plan.T_base_tcp_grasp,
                "gt_collision_free": bool(gt_plan.collision_free),
                "gt_reasons": list(gt_plan.reasons),
                "T_error_m": None, "rot_error_deg": None,
                "e_n_m": None, "e_t_m": None, "e_z_m": None,
                "accepted": False, "selected": None,
                "target_observed": False, "any_target_observed": False,
                "confidence": 0.0, "reasons": [],
            }
            row.update({key: float(meta[key]) for key in
                        ("sigma_z", "hole_fraction", "outlier_fraction", "gain",
                         "valid_fraction") if key in meta})
            if args.depth_model == "line_laser":
                row.update({key: meta[key] for key in (
                    "scan_axis", "scan_fill", "laser_side", "laser_baseline_m",
                    "shadow_fraction", "dropout_fraction", "mixed_fraction",
                    "profiles_per_pixel", "scan_pitch_px", "valid_fraction")
                    if key in meta})
            try:
                result = localize(frame, cad_model, target, finger, config)
                _row_from_result(row, result, T_gt, target)
                if row.get("accepted"):
                    row.update(pose_error(row["T_base_part_estimate"], T_gt))
                    row.update(target_errors(row["T_base_target_estimate"], T_gt, target))
            except NoInstanceError as error:
                row["error"] = f"NoInstanceError: {error}"
            except Exception as error:  # 记录失败帧，不掩盖异常类型。
                row["error"] = f"{type(error).__name__}: {error}"

            rows.append(row)
            if not args.no_contact_sheet and len(sheet_rows) < args.sheet_frames:
                tiles = render_tiles(frame, meta["gid"], row, T_gt, gt_plan, target)
                sheet_rows.append(tiles)
            should_save = (args.save_mode == "all"
                           or (args.save_mode == "first" and index < 3)
                           or (args.save_mode == "failures" and not row["accepted"]))
            if should_save:
                _save_failure(out, index, frame, meta, row)
            print(f"[{index + 1}/{args.frames}] yaw={row['yaw_deg']:.1f} "
                  f"accepted={row['accepted']} e_n="
                  f"{'n/a' if row['e_n_m'] is None else f'{row['e_n_m'] * 1e3:+.3f} mm'} "
                  f"target={row['target_observed']} "
                  f"error={row.get('error', '')}", flush=True)
        if not args.no_contact_sheet:
            try:
                overview = render_cell_overview(model, data, renderer)
            except Exception as error:  # 整体视图失败不应抹掉定位结果。
                print(f"cell overview failed: {type(error).__name__}: {error}", flush=True)
    finally:
        renderer.close()

    if overview is not None:
        cv2.imwrite(str(out / "cell_overview.png"), annotate_overview(overview))

    summary = summarize(rows)
    summary["elapsed_s"] = round(time.time() - t0, 3)
    summary["seed"] = args.seed
    summary["profile"] = args.profile
    summary["depth_model"] = args.depth_model
    save_rows(out / "rows.json", rows, summary)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if sheet_rows:
        tile_rows(sheet_rows, out / "contact_sheet.png",
                  header=(f"MuJoCo CAD cell | seed {args.seed} | "
                          f"{args.depth_model}/{args.profile}"
                          + (f" | scan {args.scan_axis} fill {args.scan_fill}"
                             if args.depth_model == "line_laser" else "")))
    print(json.dumps({"out": str(out), "summary": summary},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
