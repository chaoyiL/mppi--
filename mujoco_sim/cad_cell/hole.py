"""插入孔的静态几何检查：内腔尺寸与现有模块插入截面的间隙/干涉。

本模块只读 STL，不依赖 MuJoCo、相机或设备。它回答一个具体问题：
“按当前入库的 module_merged.stl 与用户给的 0.1 mm 间隙孔，整段插入是否可行？”
结论写入 JSON，供视觉验证时附带，不参与定位/渲染决策。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .constants import (
    ASSETS_DIR,
    CABINET_BODY_NAME,
    CABINET_FRONT_Y_M,
    CABINET_BACK_Y_M,
    CABINET_PORT_COLUMNS,
    CABINET_PORT_PITCH_X_M,
    CABINET_PORT_PITCH_Y_M,
    CABINET_PORT_ROWS,
    CABINET_PANEL_TOP_Z_M,
    CABINET_PANEL_THICKNESS_M,
    CABINET_PORT_OPENING_Z_M,
    CABINET_PORT_RECESS_M,
)

HOLE_MESH_PATH = ASSETS_DIR / "hole.stl"
MODULE_MESH_PATH = ASSETS_DIR / "module_merged.stl"

# 孔内腔的关键尺寸（由 STL 顶点坐标直接读出，单位 m）。
HOLE_INNER_WIDTH_M = 0.0181
HOLE_INNER_HEIGHT_M = 0.0086
HOLE_INNER_DEPTH_M = 0.0595
HOLE_OUTER_WIDTH_M = 0.0185
HOLE_OUTER_HEIGHT_M = 0.0090
HOLE_WALL_M = 0.0002


def _bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load_mesh(path, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.size == 0:
        raise ValueError(f"网格没有顶点：{path}")
    return vertices.min(axis=0), vertices.max(axis=0)


def module_front_section_height_m(*, front_length_m: float = 0.060) -> float:
    """模块本体前端 ``front_length_m`` 段的最大高度（part 系 z 范围）。

    插入方向按模块长度 -Y 向前；``y >= body_max_y - front_length`` 为插入段。
    该值用于和孔内高比较，不假设孔的实际插入方向。
    """
    mesh = trimesh.load_mesh(MODULE_MESH_PATH, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    body = vertices[vertices[:, 1] >= vertices[:, 1].max() - front_length_m]
    if len(body) == 0:
        raise ValueError("模块前端没有顶点")
    return float(body[:, 2].max() - body[:, 2].min())


def report() -> dict[str, Any]:
    hole_lower, hole_upper = _bounds(HOLE_MESH_PATH)
    module_lower, module_upper = _bounds(MODULE_MESH_PATH)
    module_body_width = float(module_upper[0] - module_lower[0])
    module_body_height = float(module_upper[2] - module_lower[2])
    front_height = module_front_section_height_m()
    width_clearance = HOLE_INNER_WIDTH_M - module_body_width
    height_clearance = HOLE_INNER_HEIGHT_M - module_body_height
    front_height_clearance = HOLE_INNER_HEIGHT_M - front_height
    return {
        "units": "m",
        "cabinet": {
            "body": CABINET_BODY_NAME,
            "columns": CABINET_PORT_COLUMNS,
            "rows": CABINET_PORT_ROWS,
            "port_count": CABINET_PORT_COLUMNS * CABINET_PORT_ROWS,
            "front_y_m": CABINET_FRONT_Y_M,
            "back_y_m": CABINET_BACK_Y_M,
            "pitch_x_m": CABINET_PORT_PITCH_X_M,
            "pitch_y_m": CABINET_PORT_PITCH_Y_M,
            "panel_top_z_m": CABINET_PANEL_TOP_Z_M,
            "panel_thickness_m": CABINET_PANEL_THICKNESS_M,
            "port_opening_z_m": CABINET_PORT_OPENING_Z_M,
            "port_recess_m": CABINET_PORT_RECESS_M,
            "opening_normal_world": [0.0, 0.0, 1.0],
        },
        "hole": {
            "mesh": str(HOLE_MESH_PATH),
            "outer_bounds_m": [hole_lower.tolist(), hole_upper.tolist()],
            "outer_width_m": HOLE_OUTER_WIDTH_M,
            "outer_height_m": HOLE_OUTER_HEIGHT_M,
            "inner_width_m": HOLE_INNER_WIDTH_M,
            "inner_height_m": HOLE_INNER_HEIGHT_M,
            "inner_depth_m": HOLE_INNER_DEPTH_M,
            "wall_m": HOLE_WALL_M,
            "opening": "+Z",
        },
        "module": {
            "mesh": str(MODULE_MESH_PATH),
            "bounds_m": [module_lower.tolist(), module_upper.tolist()],
            "body_width_m": module_body_width,
            "body_height_m": module_body_height,
            "front_60mm_max_height_m": front_height,
        },
        "clearance": {
            "width_m": width_clearance,
            "height_full_section_m": height_clearance,
            "height_front_60mm_m": front_height_clearance,
            "width_fits": bool(width_clearance >= 0.0),
            "height_full_section_fits": bool(height_clearance >= 0.0),
            "height_front_60mm_fits": bool(front_height_clearance >= 0.0),
        },
        "conclusion": (
            "宽度方向约 0.1 mm 总间隙；但现有 module_merged.stl 的本体高度 "
            f"{module_body_height * 1e3:.2f} mm 大于孔内高 {HOLE_INNER_HEIGHT_M * 1e3:.2f} mm，"
            "按该网格整段插入会干涉。需确认实际模块型号/插入端截面，或该孔对应的模块变体。"
        ),
    }


def save_report(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report(), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return path
