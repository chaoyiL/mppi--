# 六自由度 TCP 几何仿真环境

这是一个独立的 MuJoCo 场景，包含手动六自由度 TCP 控制和 MPPI 实验。`sim.py` 用于场景查看，`mppi.py` 用于随机初态下的自动规划、评估和回放。

MPPI 的运行命令、随机初始化、相交体积代价和输出解释见 [MPPI_README.md](MPPI_README.md)。

[加入 UR5 前的五轨迹同步回放 GIF](outputs/mppi_block36_batch10/five_trajectory_replays.gif)

橙色是 object，半透明蓝色是障碍，绿色是墙。黄色球标记 TCP，红色球标记目标 TCP。红、绿、蓝坐标轴分别表示 X、Y、Z。启用机器人后显示导入的夹爪外观，原有两块方盒夹爪仍用于碰撞和侵入代价。

## 启动

当前项目已有可用的 Python 3.11 / MuJoCo 3.3.7 环境。在 `D:\Projects\mppi测试` 中运行：

```powershell
.\Insertion_Sim\.venv\Scripts\python.exe .\mppi_test\sim.py view
```

窗口默认显示整台机械臂。按 `1` 切换工作区俯视图，`2` 切换工作区近景，`3` 返回机械臂全景。鼠标使用 MuJoCo 标准的旋转、平移、缩放操作。

| 按键 | 操作（世界坐标系） |
| --- | --- |
| W / S | TCP 沿 +X / −X 移动 10 mm |
| A / D | TCP 沿 +Y / −Y 移动 10 mm |
| Q / E | TCP 沿 +Z / −Z 移动 10 mm |
| I / K | 绕 X 轴旋转 +5° / −5° |
| J / L | 绕 Y 轴旋转 +5° / −5° |
| U / O | 绕 Z 轴旋转 +5° / −5° |
| R | 回到初始 TCP 位姿 |
| P | 在终端打印相交、墙间距和目标误差 |
| Esc | 关闭窗口 |

需要独立安装时，使用 Python 3.11：

```powershell
python -m pip install -r .\mppi_test\requirements.txt
python .\mppi_test\sim.py view
```

## 机器人与 TCP

场景从 `mujoco_sim/models/ur5/scene.xml` 复用 UR5 与末端夹爪。根目录 `ur.json` 的 `expected_tcp_m_rad` 定义 `tool0` 到 `ur_tcp` 的位置和旋转向量，单位为 m 和 rad。工作区整体抬高 350 mm，默认 TCP 高度 375 mm。物体 TCP 与目标 TCP 均为 Z 向前、X 向下、Y 沿世界 +Y，物体 TCP 位于物体后端面。

仿真开始时优先选择肘部抬高的 IK 解，后续以上一步关节角为初值保持两个 TCP 对齐。执行找不到 IK 解时保留上一位姿。`trajectory_opt.py` 在规划阶段也检查整条候选的连续 IK。规划碰撞与代价继续使用 object 和左右方盒夹爪，UR 与夹爪网格的碰撞掩码已关闭。关闭 `robot.enabled` 可使用原有的纯几何模式。场景快照记录本次使用的 TCP 标定。

`render` 另生成机械臂全景 `robot_overview.png`。`export` 输出的 XML 引用 `mujoco_sim` 中的原始网格，并保存两个 TCP 已对齐的 `aligned_start` 关键帧。

## 配置与几何定义

直接修改 `config.json`，重新运行即可生效。全部长度使用 **m**；四元数使用 **[w, x, y, z]**，会自动归一化。世界 Z 轴向上。

| 配置项 | 当前配置值 | 含义 |
| --- | --- | --- |
| `object.a` | 0.01 | 长方体沿 TCP 局部 X 的完整尺寸 |
| `object.b` | 0.006 | 长方体沿 TCP 局部 Y 的完整尺寸，可独立设置 |
| `object.c` | 0.02 | 长方体沿 TCP 局部 Z 的长轴尺寸，必须大于 a 和 b |
| `object.tcp_end` | negative_z | 物体沿 TCP 局部 +Z 向前伸出 |
| `object.initial_tcp_position` | [0.58, 0, 0.375] | 初始 TCP 位置，与目标相距 40 mm |
| `object.initial_tcp_quaternion` | [0.7071, 0, 0.7071, 0] | 局部 +Z 向前，局部 +X 向下 |
| `object.marker_radius` | 0.001 | 黄色 TCP 球半径，完整直径为 2 mm |
| `object.frame_length` | 0.006 | TCP 坐标轴显示长度，当前为 6 mm |
| `grippers.left`、`grippers.right` | 各 22×32×20 mm | `face_width` 沿局部 X，`face_height` 沿局部 Z，`thickness` 沿局部 Y。JSON 内使用米 |
| `grippers.layout` | fingertip | 两指的指尖端面与 object 后端共面，TCP 位于两指之间 |
| `grippers.gap` | 0 | 每侧夹持面超出 object 半宽的额外横向间距 |
| `constraints.object_obstacle_clearance` | 0.00005 | object 与障碍的最小分离间距，单位 m |
| `obstacle.length` | 0.04 | U 形带的外轮廓总长：左端最外点至右侧开口 |
| `obstacle.width` | 0.016 | U 形带的外轮廓总宽 |
| `obstacle.band_width` | 0.003 | 蓝色带在俯视平面内的宽度 |
| `obstacle.thickness` | 0.01 | 蓝色带在 Z 方向的完整高度（10 mm） |
| `obstacle.center_x` | 0.63 | 带的外轮廓包围盒 X 中心，可独立于墙设置 |
| `obstacle.center_y`, `center_z` | 0, 0.375 | 带的横向中心和高度中心 |
| `obstacle.arc_segments` | 48 | 左侧半圆的分段数 |
| `wall.x` | 0.65 | 墙面 X 坐标，物体必须位于墙的左侧 |
| `wall.clearance` | 0.001 | 额外硬安全间距，默认 1 mm |
| `wall.base_z` | 0.35 | 绿色墙片的底部高度 |
| `wall.visual_width`, `visual_height`, `visual_thickness` | 0.036, 0.04, 0.003 | 绿色墙片的显示尺寸（36×40×3 mm） |
| `target.position` | [0.62, 0, 0.375] | 目标 TCP 位置 |
| `target.quaternion` | [0.7071, 0, 0.7071, 0] | 目标姿态，各对应坐标轴与初始 TCP 同向 |
| `target.marker_radius` | 0.001 | 红色目标球半径，完整直径为 2 mm |
| `target.frame_length` | 0.006 | 目标坐标轴显示长度，当前为 6 mm |

物体尺寸为 **a × b × c**，当前为 **10 × 6 × 20 mm**。a、b 分别沿 TCP 局部 X、Y，c 沿局部 Z，要求 `0 < a, b < c`。a 和 b 无大小顺序要求，旧配置未提供 b 时默认取 a。两块 gripper 分别位于局部 +Y 和 −Y，随 object 一起受 TCP 控制。使用 `fingertip` 布局时，两块夹爪的指尖与 object 后端同在局部 Z = 0 平面，夹爪从该平面向后延伸，object 向前伸出。默认初始和目标姿态下，前方为世界 +X。旧场景快照缺少 `layout` 时按 `centered` 布局加载。

**TCP 原点位于两指指尖内侧边缘的中点，也是 object 后端面的中心**。所有平移、旋转和目标位姿均以它为基准。`object.tcp_end` 决定 object 相对于局部 Z 轴伸出的方向：

- `positive_z`：原先的 +Z 端面，物体沿 TCP 的局部 −Z 方向延伸 c，几何中心为 `(0, 0, −c/2)`。
- `negative_z`：另一端面，物体沿 TCP 的局部 +Z 方向延伸 c，几何中心为 `(0, 0, +c/2)`。

端面选择决定 TCP 原点与物体的相对位置，坐标轴方向由配置四元数决定。默认物体从 TCP 向世界 +X 延伸。目标处物体最大 X 为 0.64 m，与墙面相距 10 mm。旧配置未指定 `tcp_end` 时使用 `positive_z`。

蓝色区域按所给图的 **XY 俯视轮廓** 建模：上、下两条直带在左侧通过半圆相连，中间留空。半圆外半径为 `width/2`，内半径为 `width/2 − band_width`。整体长宽均含蓝色带本身；内侧直段净宽为 `width − 2*band_width`。

三个位置参数 `center_x`、`center_y`、`center_z` 定位整个障碍区域外轮廓包围盒的中心。X 范围为 `center_x ± length/2`，Y 范围为 `center_y ± width/2`，Z 范围为 `center_z ± thickness/2`。当前配置的 Z 范围是 0.370～0.380 m，完整高度为 0.010 m。`thickness` 控制高度大小，`center_z` 控制高度位置。

障碍的 X 位置与墙的 `wall.x` 独立。希望右侧开口正好接墙时，设置 `center_x = wall.x − length/2`；当前为 0.63 m。旧配置未提供 `center_x` 时仍沿用这一接墙规则。半圆采用 `arc_segments` 段折线近似。

## 障碍与墙约束

Gripper 与障碍允许接触，MPPI 按两侧 gripper 与障碍的相交体积之和施加软惩罚。纯贴面接触有一个小的最小代价。`soft_penetration_m` 和 `gripper_intersections` 可用于观察夹爪接触。当前目标处两侧夹爪合计相交约 545 mm³，object 与障碍分离约 2 mm，整套夹具与墙间距为 10 mm。

Object 与障碍为硬约束。分离轴检测覆盖整个 object，障碍由两条直棱柱和半圆凸分段组成。`set_tcp_pose` 和 `step_twist` 对完整扫掠轨迹检查最小分离间距。`object_obstacle_valid` 表示位姿是否满足该约束。

墙是法向朝 −X 的无限平面，绿色墙片用于显示。object 和两侧 gripper 的最大 X 均须小于 `wall.x − wall.clearance`。违反任一硬约束的运动命令会整体拒绝，保留原位姿。

这是无重力的运动学实验环境。通过下列接口控制时启用严格的扫掠检查。单独加载 XML 时，MuJoCo 使用墙碰撞平面与 object/障碍的接触几何。地面用于视觉参考。

## 后续代码接入

从项目根目录执行 Python：

```python
from mppi_test import TCPEnvironment

env = TCPEnvironment()
target = env.config["target"]

# TCP 位置与 wxyz 四元数；返回是否允许整段运动。
accepted = env.set_tcp_pose([0.585, 0, 0.375], target["quaternion"])

# 世界坐标系的 [vx, vy, vz, wx, wy, wz]，单位 m/s、rad/s。
info = env.step_twist([0.005, 0, 0, 0, 0, 0.1], dt=0.05)

# 只查询候选位姿，不改变场景；不合法的候选也可以查询。
metrics = env.evaluate_pose(target["position"], target["quaternion"])
position, quat = env.tcp_pose
env.reset()
```

`set_tcp_pose` 的运动定义为 TCP 位置线性插值、姿态最短球面插值。墙检查用旋转角点的弦高上界递归证明整段安全；不能证明时保守拒绝。`step_twist` 的角速度沿世界固定轴积分；大角度动作拆分后检查，避免整圈旋转只检查相同的起终点。接口是几何控制，不是机械臂伺服或力控制模型。

## 验证与导出

在项目根目录运行：

```powershell
.\Insertion_Sim\.venv\Scripts\python.exe -m unittest discover -s mppi_test -v
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\sim.py check
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\sim.py render
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\sim.py export
```

`render` 输出 `outputs/perspective.png`、`top.png`、`preview.png`；`export` 根据当前配置生成 `scene.xml` 快照。修改配置后，`view` 和 `render` 会即时重建场景；需要使用独立 XML 时重新执行 `export`。可用 `--config other.json` 选择其他配置，或用 `--output` 修改导出目录/文件。

实现参考：[MuJoCo 3.3.7 Python 与 passive viewer 文档](https://mujoco.readthedocs.io/en/3.3.7/python.html)。
