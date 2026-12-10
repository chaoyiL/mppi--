"""整机实验的可视化：RGB/depth/有效区拼图与 contact sheet；不连接设备。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2
import numpy as np

from . import constants


def _project(points_base: np.ndarray, frame: Any) -> np.ndarray:
    points = np.asarray(points_base, dtype=np.float64)
    T = np.asarray(frame.T_base_camera, dtype=np.float64)
    points_camera = (T[:3, :3].T @ (points - T[:3, 3]).T).T
    uv, _ = cv2.projectPoints(points_camera, np.zeros(3), np.zeros(3),
                              frame.K, frame.dist)
    return uv.reshape(-1, 2)


def _seam_segment(T_base_part: np.ndarray, target: Any,
                  half_width_m: float = 0.009) -> np.ndarray:
    center = np.asarray(T_base_part[:3, :3] @ target.point_part_m
                        + T_base_part[:3, 3], dtype=np.float64)
    tangent = np.asarray(T_base_part[:3, :3] @ target.tangent_part, dtype=np.float64)
    return np.vstack((center - tangent * half_width_m, center + tangent * half_width_m))


def _cross(image: np.ndarray, uv: np.ndarray, color, size: int = 8) -> None:
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
        return
    cv2.line(image, (u - size, v), (u + size, v), color, 2)
    cv2.line(image, (u, v - size), (u, v + size), color, 2)


def render_tiles(frame: Any, gid: np.ndarray, row: Mapping[str, Any],
                 T_base_part_gt: np.ndarray, gt_plan: Any, target: Any) -> list[np.ndarray]:
    """返回 RGB、深度、有效区三张 BGR 图，带 GT seam/TCP 与结果文字。"""
    rgb = cv2.cvtColor(np.asarray(frame.rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR).copy()
    uvs = _project(_seam_segment(T_base_part_gt, target), frame)
    if np.isfinite(uvs).all():
        cv2.line(rgb, tuple(np.round(uvs[0]).astype(int)),
                 tuple(np.round(uvs[1]).astype(int)), (0, 255, 255), 2)
    tcp = np.asarray(gt_plan.T_base_tcp_grasp, dtype=np.float64)
    _cross(rgb, _project(tcp[None, :3, 3], frame)[0], (255, 255, 0), 10)
    accepted = bool(row.get("accepted"))
    color = (0, 220, 0) if accepted else (0, 0, 255)
    est = row.get("T_base_tcp_estimate")
    if est is not None:
        _cross(rgb, _project(np.asarray(est, dtype=np.float64)[None, :3, 3], frame)[0],
               color, 7)
    def number(key: str, scale: float = 1.0) -> str:
        value = row.get(key)
        return "n/a" if value is None else f"{float(value) * scale:+.3f}"
    lines = [
        f"yaw {row.get('yaw_deg', 0):.0f} deg  {'ACCEPT' if accepted else 'REJECT'}",
        f"e_n {number('e_n_m', 1e3)} mm  T {number('T_error_m', 1e3)} mm",
        f"rot {number('rot_error_deg')} deg  conf {row.get('confidence', 0):.2f}",
    ]
    reasons = row.get("reasons") or []
    if reasons:
        lines.append(",".join(str(item) for item in reasons)[:54])
    for index, text in enumerate(lines):
        cv2.putText(rgb, text, (12, 30 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(rgb, text, (12, 30 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1, cv2.LINE_AA)

    depth = np.asarray(frame.depth_m, dtype=np.float64)
    valid = np.asarray(frame.valid_mask, dtype=bool)
    near, far = 0.30, 0.40
    normalized = np.clip((far - depth) / (far - near), 0, 1)
    gray = np.where(valid, (normalized * 255).astype(np.uint8), 0)
    depth_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    depth_bgr[~valid] = 0
    cv2.putText(depth_bgr, f"depth {near:.2f}-{far:.2f} m", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    gid_image = np.zeros((*gid.shape, 3), np.uint8)
    gid_image[gid == 0] = (90, 90, 90)
    gid_image[gid == 1] = (190, 150, 60)
    gid_image[gid == 2] = (60, 180, 60)
    gid_image[gid == 255] = (20, 20, 20)
    cv2.putText(gid_image, "valid/instance (table/body/tab)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return [rgb, depth_bgr, gid_image]


def tile_rows(rows: Iterable[list[np.ndarray]], path: str | Path,
              header: str = "") -> Path:
    """把每行三张等大图纵向拼接，写出一张 contact sheet。"""
    rows = [row for row in rows if row]
    if not rows:
        raise ValueError("contact sheet 没有行")
    width = max(image.shape[1] for row in rows for image in row)
    height = max(image.shape[0] for row in rows for image in row)
    normalized = []
    for row in rows:
        images = []
        for image in row:
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            images.append(np.hstack([image, np.zeros((height, 4, 3), np.uint8)]))
        normalized.append(np.hstack(images))
    sheet = np.vstack([row for row in normalized])
    if header:
        bar = np.full((36, sheet.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, header, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        sheet = np.vstack([bar, sheet])
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"无法写入 contact sheet：{path}")
    return path


def depth_statistics(frame: Any) -> dict[str, float]:
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    valid = np.asarray(frame.valid_mask, dtype=bool)
    if not valid.any():
        return {"valid_fraction": 0.0, "depth_min_m": float("nan"),
                "depth_max_m": float("nan")}
    return {
        "valid_fraction": float(valid.mean()),
        "depth_min_m": float(depth[valid].min()),
        "depth_max_m": float(depth[valid].max()),
        "depth_median_m": float(np.median(depth[valid])),
    }


def render_cell_overview(model, data, renderer,
                         width: int | None = None, height: int | None = None) -> np.ndarray:
    """从上前方渲染模块 + 顶面加载机柜的整体视图；隐藏机器人/夹爪组，便于视觉核对。

    返回 BGR uint8 图像。调用方负责 ``MUJOCO_GL`` 和 ``renderer`` 生命周期。
    """
    import mujoco

    module_position = np.asarray(data.body(constants.MODULE_BODY_NAME).xpos,
                                 dtype=np.float64)
    cabinet_position = np.asarray(data.body(constants.CABINET_BODY_NAME).xpos,
                                  dtype=np.float64)
    # 机柜 body 原点在底面中心；取柜体中心（宽×深×高）参与取景。
    cabinet_center = cabinet_position + np.array([
        0.0, constants.CABINET_DEPTH_M / 2.0,
        (constants.CABINET_TOP_Z_M - constants.CABINET_BOTTOM_Z_M) / 2.0])
    lookat = (module_position + cabinet_center) / 2.0
    lookat[2] = max(lookat[2], 0.08)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = lookat
    camera.distance = 0.85
    camera.azimuth = 270.0
    camera.elevation = -55.0
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    # 组 2 为机器人/夹爪外观，组 3 为碰撞体；只保留组 0 的工件/台面/机柜。
    option.geomgroup[2] = 0
    option.geomgroup[3] = 0
    renderer.update_scene(data, camera=camera, scene_option=option)
    image = np.asarray(renderer.render(), dtype=np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def annotate_overview(image: np.ndarray, module_name: str = "module",
                      hole_name: str = "0.1 mm insertion ports") -> np.ndarray:
    """在整体视图左上角加图例；不改变几何。"""
    result = image.copy()
    lines = ["CAD cell: module + 3x4 port cabinet", "robot / gripper hidden",
             f"gray ports = {hole_name}"]
    for index, text in enumerate(lines):
        cv2.putText(result, text, (16, 32 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, text, (16, 32 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (240, 240, 240), 1, cv2.LINE_AA)
    return result
