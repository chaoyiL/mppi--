"""MuJoCo 离屏 RGB-D/分割渲染与纯 NumPy 传感器退化。

本模块只做“离屏渲染 -> 生产 :class:`RGBDFrame`”和深度/RGB 退化，不连接设备，
也不依赖临时实验目录。调用方负责：

* 设置 ``MUJOCO_GL``（headless 通常为 ``egl``）；
* 用 ``mujoco.Renderer(model, height=constants.FRAME_HEIGHT,
  width=constants.FRAME_WIDTH)`` 创建渲染器，并在结束时 ``renderer.close()``；
* 保证场景中的 ``scan_camera`` 与 :mod:`mujoco_sim.cad_cell.constants` 的固定
  俯视相机一致（1200x1200、``fx=2800``、``fovy=constants.FOVY_RAD``）。

坐标与单位：

* 渲染深度是 **相机 z 方向** 的米制距离（相机光学系 +Z），不是归一化深度；
* ``RGBDFrame.T_base_camera`` 固定为 ``constants.T_BASE_CAMERA``（相机光学系 ->
  Base），与 :func:`camera_pose` 返回的 world 系位姿区分；
* 所有深度/噪声 sigma 均以米为单位。

``depth_model='ideal'`` 只搬运 MuJoCo 深度；``depth_model='gaussian'`` 在有效像素上
叠加轴向高斯噪声、0.1 mm 量化、随机空洞、飞点和按 gid 边缘的随机缺失；
``depth_model='line_laser'`` 调用 :mod:`mujoco_sim.cad_cell.line_laser` 叠加线激光
三角测量/遮挡/扫描采样误差。退化只使用传入的 ``numpy.random.Generator``，
不引入点云库，同 seed 可复现。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Final

import mujoco
import numpy as np

from sl_assembly.cad_grasp.recording import save_frame_npz
from sl_assembly.cad_grasp.types import RGBDFrame

from . import constants
from .line_laser import LineLaserConfig, simulate_line_laser

__all__ = [
    "GID_TABLE",
    "GID_MODULE_BODY",
    "GID_MODULE_TAB",
    "GID_OTHER",
    "DEPTH_MODELS",
    "GAUSSIAN_PROFILES",
    "make_intrinsics",
    "camera_pose",
    "render_frame",
    "save_frame",
]

# segmentation 中保留的语义 id；其他几何（机器人/孔/地面等）统一为 255。
GID_TABLE: Final[int] = 0
GID_MODULE_BODY: Final[int] = 1
GID_MODULE_TAB: Final[int] = 2
GID_OTHER: Final[int] = 255

# 场景中用于 segmentation 映射的视觉 geom 名称（与 build_scene.py 的 MJCF 对应）。
# 首选 *_visual；旧 MJCF 骨架中的 module_body/module_tab 仅在首选名缺失时回退。
BODY_VISUAL_GEOM_NAMES: Final[tuple[str, ...]] = ("module_body_visual", "module_body")
TAB_VISUAL_GEOM_NAMES: Final[tuple[str, ...]] = ("module_tab_visual", "module_tab")

DEPTH_MODELS: Final[tuple[str, ...]] = ("ideal", "gaussian", "line_laser")

MAX_DEPTH_M: Final[float] = 2.0
"""有效深度上限；超出视为无效（米）。"""

QUANTIZATION_M: Final[float] = 1e-4
"""D4500 类深度图的 0.1 mm 量化步长（米）。"""

# 高斯退化参数。sigma_z_m 是沿相机 z 轴的每帧标量 sigma 范围（米）。
# 空洞/飞点/边缘缺失比例均相对于退化前的有效像素数。
GAUSSIAN_PROFILES: Final[dict[str, dict[str, Any]]] = {
    "nominal": {
        "sigma_z_m": (30e-6, 80e-6),
        "hole_fraction": 0.002,
        "outlier_fraction": 0.0005,
        "edge_missing_fraction": 0.03,
        "outlier_offset_m": 2.0e-3,
        "rgb_gain": (0.97, 1.03),
        "rgb_noise_sigma": 0.8,
    },
    "stress": {
        "sigma_z_m": (50e-6, 200e-6),
        "hole_fraction": 0.010,
        "outlier_fraction": 0.002,
        "edge_missing_fraction": 0.08,
        "outlier_offset_m": 3.0e-3,
        "rgb_gain": (0.90, 1.10),
        "rgb_noise_sigma": 2.0,
    },
}


def make_intrinsics(
    width: int = constants.FRAME_WIDTH,
    height: int = constants.FRAME_HEIGHT,
    fx: float = constants.FX_PX,
) -> np.ndarray:
    """返回针孔相机内参 ``K``（3x3，像素单位，主点在图像中心）。

    默认值即整机俯视相机的 1200x1200、``fx=2800``；投影使用方像素
    ``fy=fx``，因此 ``fovy = 2 atan(height / (2 fx))``。
    """
    width = int(width)
    height = int(height)
    fx = float(fx)
    if width <= 0 or height <= 0:
        raise ValueError(f"图像尺寸必须为正，实际为 {width}x{height}")
    if not math.isfinite(fx) or fx <= 0:
        raise ValueError(f"fx 必须为有限正数，实际为 {fx}")
    # MuJoCo 的像素中心在像素坐标 +0.5 处；K 的主点用 (W-1)/2、
    # (H-1)/2 才与渲染/投影约定一致（1200 时 599.5，而不是 600）。
    return np.array(
        [[fx, 0.0, (width - 1) / 2.0],
         [0.0, fx, (height - 1) / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _camera_id(model: mujoco.MjModel, name: str) -> int:
    camera_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name))
    if camera_id < 0:
        raise ValueError(f"MuJoCo 模型中缺少相机 {name!r}")
    return camera_id


def camera_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    name: str = "scan_camera",
) -> np.ndarray:
    """返回 ``T_world_mujoco_camera``（MuJoCo 相机系 -> world，4x4）。

    MuJoCo 相机系为 +Z 向后、+Y 向上；转成生产光学系（+Z 向前、+Y 向下）还需右乘
    ``constants.T_CAMERA_OPTICAL``。函数会先用 ``mj_kinematics`` 更新运动学，
    使 ``qpos`` 的修改立即反映到相机位姿，不改变动力学状态。
    """
    camera_id = _camera_id(model, name)
    mujoco.mj_kinematics(model, data)
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
    return pose


def _gid_from_segmentation(model: mujoco.MjModel, seg: np.ndarray) -> np.ndarray:
    """把 MuJoCo 分割对象 id 映射为语义 gid：0=台面，1=本体，2=拉环，255=其他。"""
    if seg.ndim == 2:
        object_ids = seg
        is_geom = np.ones(seg.shape, dtype=bool)
    elif seg.ndim == 3 and seg.shape[2] >= 1:
        object_ids = seg[..., 0]
        # Renderer 返回 (object_id, object_type)；只有 geom 才参与 gid 映射，
        # 避免 body/site id 与 geom id 数值相同时被误判。
        is_geom = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM.value)
                   if seg.shape[2] >= 2 else np.ones(seg.shape[:2], dtype=bool))
    else:
        raise ValueError(f"无法识别的 segmentation 形状：{seg.shape}")

    gid = np.full(object_ids.shape, GID_OTHER, dtype=np.uint8)

    def first_geom_id(names: tuple[str, ...]) -> int | None:
        for name in names:
            geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
            if geom_id >= 0:
                return geom_id
        return None

    table_id = first_geom_id((constants.TABLE_GEOM_NAME,))
    if table_id is None:
        raise ValueError(
            f"MuJoCo 模型中缺少台面 geom {constants.TABLE_GEOM_NAME!r}；"
            "无法建立 RGB-D 有效区")
    for geom_id, out_gid in (
        (table_id, GID_TABLE),
        (first_geom_id(BODY_VISUAL_GEOM_NAMES), GID_MODULE_BODY),
        (first_geom_id(TAB_VISUAL_GEOM_NAMES), GID_MODULE_TAB),
    ):
        if geom_id is not None:
            gid[is_geom & (object_ids == geom_id)] = out_gid
    return gid


def _gid_edge_mask(gid: np.ndarray) -> np.ndarray:
    """返回 gid 的 4 邻域边缘；图像边框不算边缘。"""
    edge = np.zeros(gid.shape, dtype=bool)
    edge[1:-1, 1:-1] = (
        (gid[1:-1, 1:-1] != gid[:-2, 1:-1])
        | (gid[1:-1, 1:-1] != gid[2:, 1:-1])
        | (gid[1:-1, 1:-1] != gid[1:-1, :-2])
        | (gid[1:-1, 1:-1] != gid[1:-1, 2:])
    )
    return edge


def _degrade_depth(
    depth_m: np.ndarray,
    valid: np.ndarray,
    gid: np.ndarray,
    rng: np.random.Generator,
    profile: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """在有效像素上叠加高斯深度退化；返回 (depth, valid, meta)。"""
    params = GAUSSIAN_PROFILES[profile]
    sigma_z = float(rng.uniform(*params["sigma_z_m"]))
    depth = np.asarray(depth_m, dtype=np.float64).copy()
    valid = np.asarray(valid, dtype=bool).copy()
    n_valid = int(valid.sum())

    # 1) 轴向高斯噪声：只作用于有效像素，深度值仍为相机 z（米）。
    if n_valid:
        noise = rng.normal(0.0, sigma_z, depth.shape)
        depth[valid] += noise[valid]

    # 2) 随机空洞。
    holes = valid & (rng.random(depth.shape) < params["hole_fraction"])

    # 3) 按 gid 边缘的随机缺失（台面/本体/拉环轮廓）。
    edge = _gid_edge_mask(gid)
    edge_missing = valid & ~holes & edge & (
        rng.random(depth.shape) < params["edge_missing_fraction"])

    # 4) 飞点：有效像素上的大偏差，后处理应自行剔除。
    candidates = valid & ~holes & ~edge_missing
    outliers = candidates & (rng.random(depth.shape) < params["outlier_fraction"])
    if np.any(outliers):
        offset = rng.uniform(-params["outlier_offset_m"], params["outlier_offset_m"],
                             int(outliers.sum()))
        depth[outliers] += offset

    valid &= ~(holes | edge_missing)

    # 5) 0.1 mm 量化，然后清空无效像素并做范围保护。
    depth = np.round(depth / QUANTIZATION_M) * QUANTIZATION_M
    valid &= np.isfinite(depth) & (depth > 0.0) & (depth < MAX_DEPTH_M)
    depth[~valid] = 0.0

    denominator = max(n_valid, 1)
    meta = {
        "sigma_z": sigma_z,
        "hole_fraction": float(holes.sum() / denominator),
        "outlier_fraction": float(outliers.sum() / denominator),
        "edge_missing_fraction": float(edge_missing.sum() / denominator),
    }
    return depth, valid, meta


def _degrade_rgb(
    rgb: np.ndarray,
    rng: np.random.Generator,
    profile: str,
) -> tuple[np.ndarray, float]:
    """轻微增益/噪声；同一增益作用于三通道，保持模块/拉环主色。"""
    params = GAUSSIAN_PROFILES[profile]
    gain = float(rng.uniform(*params["rgb_gain"]))
    noise_sigma = float(params["rgb_noise_sigma"])
    work = np.asarray(rgb, dtype=np.float32) * np.float32(gain)
    if noise_sigma > 0.0:
        work += rng.normal(0.0, noise_sigma, work.shape).astype(np.float32)
    return np.clip(np.rint(work), 0.0, 255.0).astype(np.uint8), gain


def render_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    rng: np.random.Generator | None = None,
    depth_model: str = "ideal",
    profile: str = "nominal",
    line_laser: LineLaserConfig | None = None,
) -> tuple[RGBDFrame, dict[str, Any]]:
    """渲染一帧 MuJoCo 俯视 RGB-D/分割，并可选叠加传感器退化。

    参数
    ----
    model, data : 已加载的 MuJoCo 模型/状态；每帧先 ``mj_forward`` 保证 ``qpos``
        修改后的几何与相机位姿生效。
    renderer : 调用方创建的 ``mujoco.Renderer``（1200x1200），本函数不创建/关闭。
    rng : ``numpy.random.Generator``；``gaussian`` 和 RGB 噪声仅使用该 generator，
        同 seed 得到逐位一致的帧。
    depth_model : ``ideal`` 只返回 MuJoCo 深度；``gaussian`` 叠加高斯退化；
        ``line_laser`` 叠加线激光三角测量/阴影/扫描采样。
    profile : ``nominal`` 或 ``stress``；线激光同时用作误差档位。
    line_laser : 线激光扫描配置；``depth_model='line_laser'`` 时省略则用默认值。

    返回
    ----
    (frame, meta) : ``frame`` 是生产 ``RGBDFrame``（depth 为相机 z 米制，无效处 0，
    ``T_base_camera=constants.T_BASE_CAMERA``）；``meta`` 至少包含
    ``depth_model/profile/sigma_z/hole_fraction/outlier_fraction/gain/valid_fraction``，
    并附带不写入 ``RGBDFrame`` 的 ``gid``。
    """
    if depth_model not in DEPTH_MODELS:
        raise ValueError(f"depth_model 必须为 {DEPTH_MODELS} 之一，实际为 {depth_model!r}")
    if profile not in GAUSSIAN_PROFILES:
        raise ValueError(
            f"profile 必须为 {tuple(GAUSSIAN_PROFILES)} 之一，实际为 {profile!r}")
    if rng is None:
        rng = np.random.default_rng()
    elif not isinstance(rng, np.random.Generator):
        raise TypeError("rng 必须为 numpy.random.Generator")

    # 保证 qpos/控制输入修改后的几何和相机位姿已经生效；mj_step 后重复调用无副作用。
    mujoco.mj_forward(model, data)

    # 每帧只 update_scene 一次，随后分别渲染 RGB、分割和深度。
    renderer.update_scene(data, camera=constants.CAMERA_NAME)
    rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()

    renderer.enable_segmentation_rendering()
    try:
        segmentation = np.asarray(renderer.render()).copy()
    finally:
        renderer.disable_segmentation_rendering()

    # MuJoCo depth 渲染返回相机 -Z 方向的米制距离（相机 z），不是归一化深度；
    # Renderer.render() 已反解 OpenGL 投影，无需再乘近远裁剪面。
    renderer.enable_depth_rendering()
    try:
        depth = np.asarray(renderer.render(), dtype=np.float32).copy()
    finally:
        renderer.disable_depth_rendering()

    if rgb.shape[:2] != depth.shape:
        raise RuntimeError(
            f"RGB/深度尺寸不一致：rgb={rgb.shape[:2]} depth={depth.shape}")

    gid = _gid_from_segmentation(model, segmentation)
    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & (depth < MAX_DEPTH_M)
        & (gid != GID_OTHER)
    )
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    valid = np.asarray(valid, dtype=bool)

    if depth_model == "ideal":
        gain = 1.0
        degraded_depth = depth
        meta: dict[str, Any] = {
            "sigma_z": 0.0,
            "hole_fraction": 0.0,
            "outlier_fraction": 0.0,
            "edge_missing_fraction": 0.0,
        }
    elif depth_model == "line_laser":
        if line_laser is None:
            line_laser = LineLaserConfig(profile=profile)
        if line_laser.profile != profile:
            raise ValueError(
                f"line_laser.profile={line_laser.profile!r} 与 profile={profile!r} 不一致")
        degraded_depth, valid, laser_meta = simulate_line_laser(
            model, data, depth, gid, valid, make_intrinsics(
                width=depth.shape[1], height=depth.shape[0],
                fx=constants.FX_PX * depth.shape[0] / constants.FRAME_HEIGHT),
            constants.T_BASE_CAMERA,
            profile=line_laser.profile, scan_axis=line_laser.scan_axis,
            scan_fill=line_laser.scan_fill, laser_side=line_laser.laser_side,
            triangulation_angle_deg=line_laser.triangulation_angle_deg,
            add_shadow=line_laser.add_shadow, rng=rng)
        gain = 1.0
        meta = {
            "sigma_z": laser_meta["sigma_z_median_m"],
            "hole_fraction": laser_meta["dropout_fraction"],
            "outlier_fraction": laser_meta["ghost_fraction"],
            "edge_missing_fraction": laser_meta["edge_dropout_fraction"],
            **laser_meta,
        }
    else:
        degraded_depth, valid, degradation = _degrade_depth(
            depth, valid, gid, rng, profile)
        rgb, gain = _degrade_rgb(rgb, rng, profile)
        meta = degradation

    height, width = rgb.shape[:2]
    # 固定 fx=2800 对应 1200x1200；渲染分辨率变化时按高度等比缩放以保持 fovy。
    fx = constants.FX_PX * height / constants.FRAME_HEIGHT
    intrinsics = make_intrinsics(width=width, height=height, fx=fx)

    frame = RGBDFrame(
        rgb=np.asarray(rgb, dtype=np.uint8),
        depth_m=np.asarray(degraded_depth, dtype=np.float32),
        valid_mask=valid,
        K=intrinsics,
        dist=np.zeros(5, dtype=np.float64),
        T_base_camera=constants.T_BASE_CAMERA,
    )
    meta.update(
        depth_model=depth_model,
        profile=profile,
        gain=float(gain),
        valid_fraction=float(valid.mean()),
        gid=gid,
    )
    return frame, meta


def save_frame(frame: RGBDFrame, path: str | Path) -> Path:
    """把 RGBDFrame 保存为 ``.npz``；直接复用生产记录实现。"""
    return save_frame_npz(frame, path)
