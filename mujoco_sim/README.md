# UR5 MuJoCo

用 Python 和 MuJoCo 只读跟随 UR 实机及 Hand-E 实际开度。
UR 地址默认来自 `configs/local/ur.json`，夹爪默认使用 `configs/local/hande.json`。

相关脚本、模型、网格和许可证统一放在本目录，常规依赖统一在根目录 `requirements.txt`；
Xensim 与实物 XenseSDK 的隔离环境见本页后文。脚本按自身位置查找模型，不依赖启动时的工作目录。

模型来自 [UR 官方模型仓库](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description)，固定版本为 `39242984dc8d1fff9584c922c17c69c58df3591d`。只使用其中的网格、运动学、质量、惯量、关节限制等数据，直接转换成独立 URDF 和 MuJoCo MJCF；不需要 ROS、Gazebo 或 xacro。

## 运行

带 Xensim 触觉的主窗口使用下文的 CPython 3.11 `xense-sim` 环境；只需机器人显示时，
可在按 [工作区安装说明](../README.md)建立的 Python 3.12 环境中使用 `--no-tactile`。
以下命令从仓库根目录运行。首次检出后，先按 [UR 配置说明](../ur_control/README.md#配置)
准备 `configs/local/ur.json`，再生成模型（只处理本地资源，不连接设备）：

```bash
python -m mujoco_sim.build_ur_mujoco
```

生成器默认读取该 UR 配置的 `expected_tcp_m_rad[5]` 作为夹爪绕 `tool0` Z 轴的安装角，单位 rad。
使用其他 UR 配置时传入 `--config 路径`；离线生成可使用 `--config configs/ur.example.json`。
缺少期望 TCP 或旋转向量的 `rx`、`ry` 非零时直接报错。修改配置中的转角后需重新生成模型并重启窗口。

在本机桌面终端中运行：

```bash
conda activate xense-sim
python -m mujoco_sim.ur_mujoco                          # 机器人主窗口 + 独立实物/仿真触觉窗口
python -m mujoco_sim.ur_mujoco --ip 192.168.1.200       # 覆盖机器人 IP
python -m mujoco_sim.ur_mujoco --xense-displacement-mm -5  # 两侧 XENSE 各向中心移动 5 mm
python -m mujoco_sim.ur_mujoco --no-real-tactile       # 保留 FEM 仿真，仅关闭实物读取
python -m mujoco_sim.ur_mujoco --no-tactile            # 关闭整个触觉窗口，可使用项目 Python 3.12 环境
```
已移除离线仿真及 `--demo`、`--live` 选项，窗口默认隐藏右侧控制面板。
连接失败或断开会报错退出，不显示离线替代状态。

机械臂侧只建立 `RTDEReceiveInterface`，读取关节角和实际 TCP；夹爪侧不打开串口，只读取
仓库根目录 `runs/hande_state.json` 中由 teleop 发布的实际编码器位置。
程序不上传 URScript、修改 TCP、激活或移动夹爪。

模型固定加载 `models/ur5/scene.xml`。`configs/local/ur.json` 的 `host` 指定机器人 IP，
`receive_frequency_hz` 指定接收频率，与 UR 模块共用配置。`--config` 可选用另一份配置，
`--ip` 覆盖机器人地址。画面中的 TCP 始终使用实机状态，不使用本地偏置预览。
TCP 显式设置见 [UR 控制接口](../ur_control/README.md#命令行与手动点动)。

没有图形桌面时可以读取实机状态（此命令也会连接机器人）：

```bash
python -m mujoco_sim.ur_mujoco --headless --seconds 5
```

## Hand-E 实时宽度显示

`teleop.cli` 和 `teleop.hande_cli` 每次收到夹爪实际回复后，都会原子更新仓库内固定的
`runs/hande_state.json`；`ur_mujoco.py` 始终从同一绝对路径读取，不再接受路径参数，也不受启动工作目录影响。
两侧观测并非同步采样，不用于时间配准。夹爪须已激活且无故障；文件缺失、状态异常或观测超过
`--hande-max-age-s`（默认 0.5 s）时直接报错退出。

同一串口不能由点动程序与仿真重复打开。需要边操作边观察时，从仓库根目录运行：

```bash
# 终端 1：控制夹爪并自动发布实际回复；按 G 显式启用
python -m teleop.hande_cli jog
# 也可改用联合控制：python -m teleop.cli

# 终端 2：夹爪就绪后启动仿真，自动读取固定共享文件
python -m mujoco_sim.ur_mujoco
```

写入方在运动内部和空闲轮询时持续发布 `gPO` 实际位置及采样时间；读方使用原始采样时间检查有效期，
不会因重复读文件把旧观测视为新数据。控制程序退出后，残留文件会在有效期结束时被拒绝。

毫米宽度通过 [Hand-E 两点标定接口](../hande_control/README.md#宽度换算与观测共享)从编码器位置换算，
默认按 50 mm 标称行程估计，不代表对 XENSE 接触面间距的直接测量。可用以下参数填写实测标定：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--hande-open-width-mm` / `--hande-closed-width-mm` | `50` / `0` | 全开/全闭时的实际开口宽度，mm |
| `--hande-open-raw` / `--hande-closed-raw` | `0` / `255` | 对应两端的实测编码器原始值 |

模型按反馈开度比例显示，全开时两侧原点为 `y=±24.8 mm`，全闭时均为 `y=0`：

```text
开度比例 = (全闭 raw - 实际 gPO) / (全闭 raw - 全开 raw)
y1 = 24.8 × 开度比例，y2 = -y1    （mm）
q = y1 - 24.8                    （mm，第一侧相对全开位置的位移）
```

例如半开时 `y=±12.4 mm`；默认标定下换算宽度为 30 mm 时，开度为 60%，`y=±14.88 mm`。
毫米标定用于宽度读数，显示位置使用该宽度在全闭/全开端点之间的比例，避免 50 mm 与模型原点间距
49.6 mm 的差异导致全闭时原点交叉。原 `--xense-reference-width-mm` 参数已移除。
无窗口模式输出最终换算宽度及实际位置 raw，便于核对；不连接夹爪时可显式选择原有
`--xense-displacement-mm 数值` 固定显示模式；该模式仍连接 UR，但不读取夹爪共享文件。

## 文件

| 文件 | 用途 |
| --- | --- |
| `ur_mujoco.py` | 运行入口 |
| `tactile.py` | Xensim FEM 计算及实物/仿真窗口编排 |
| `../xense/` | XenseSDK 实物读取、子进程管理、数据协议及共用触觉面板绘制 |
| `../requirements.txt` | 全项目统一依赖，含仿真、实机跟随及模型生成 |
| `models/ur5/ur5.urdf` | 从官方参数生成的独立 UR5 URDF |
| `models/ur5/scene.xml` | UR5 MuJoCo 场景、执行器及初始位置 |
| `models/ur_official/` | 官方原始参数、网格和许可证 |
| `models/gripper/ROBOTIQ.STL` | 用户提供的夹爪外观网格，坐标数值按米使用 |
| `models/gripper/XENSE.STL` | 两侧传感器的完整外观网格，坐标数值按米使用 |
| `models/gripper/XENSE_SHELL.STL` | 传感器外壳碰撞网格，坐标数值按米使用 |
| `models/gripper/TACT_SURFACE.STL` | 接触面碰撞网格，坐标数值按米使用 |
| `models/HOLE.STL` | 固定孔模型外观网格，坐标数值按米使用 |
| `build_ur_mujoco.py` | 可复现的下载、转换脚本 |

URDF 和 MJCF 均使用相对网格路径，复制模型目录时带上其中的 `assets/`。
整体迁移时可复制整个 `mujoco_sim/`，保留官方资源及许可证；生成脚本也在本目录内读写模型。

## 坐标与显示范围

- 世界坐标系 `world` 的原点位于台子底面中心 `(0, 0, 0) m`，比机器人 `base_link` 原点低 25 mm，比地面平面高 2 mm。世界 X/Y 轴与台子坐标轴同向，+Z 向上。
- `base_link` 保持机器人控制器的 **Base** 坐标定义；六个关节顺序与 `getActualQ()` 一致，角度为 rad。
- 机器人下方有 250×250×25 mm 的固定台子，水平中心对齐 `base_link`。台子通过独立 `base_platform` 连杆固定于世界，方向与世界坐标轴一致；底面世界 `z=0`、顶面 `z=0.025 m`。机器人 `base_link` 直接固定于世界，安装位置为 `(0, 0, 0.025) m`，相对台子绕 +Z 旋转 **+45°（俯视逆时针）**，机械臂整体随之旋转。原地面保持世界 `z=-0.002 m`。台子仅用于外观显示，无新增自由度或碰撞体。
- `hole` 直接固定在 `world` 下，原点世界坐标为 `(0.300, -0.450, 0) m`。以 `HOLE.STL` 自身原点为旋转中心，先绕初始局部 +X 轴旋转 180°，再绕旋转后的局部 +Z 轴旋转 180°，即 `R_WORLD_HOLE = R_x(π) @ R_z(π)`；安装平移不参与旋转。保留网格的米制尺寸和原点，位姿独立于台子和机器人基座的安装变换。旋转后网格的世界 Z 范围约为 `[0, 103.6] mm`。当前仅作外观，无碰撞体；MJCF 外观位于组 0，可被触觉相机观察。
- 绿色 `tool0` 标记是零工具偏置的法兰工具坐标；橙色 `tcp_actual` 标记显示 `getActualTCPPose()` 返回的当前 TCP。控制器数据仍以 `base_link`（Base）为参考，仅在显示时通过安装变换 `T_WORLD_BASE` 转到世界：`p_world = R_world_base @ p_base + t_world_base`，`R_world_tcp = R_world_base @ R_base_tcp`。两者均显示坐标轴；零偏置时可重合。不会保留修改前的历史 TCP。
- 实机模式下两个标记不同可能来自实际工具偏置或该台机器人的几何标定。默认机械臂使用官方标称参数，不自动读取实机标定。夹爪外观固定加载下述 ROBOTIQ 网格，其他夹具、相机等附件需另行添加。
- `robotiq` 通过固定关节连接到 `tool0`，平移为零，绕 `tool0` 的 Z 轴旋转，安装角在生成时读取上述 UR 配置；网格保留 STL 的原点、坐标轴和比例。ROBOTIQ 网格保持固定且仅用于外观，两侧 XENSE 随夹爪整体旋转，通过下述关节滑动并带有网格凸包碰撞体；这些模型配置不改变实机 TCP。
- 实机跟随模式把接收到的关节角写入 MuJoCo 后调用 `mj_forward()`，属于运动学同步显示；不会用物理积分改变测得的姿态。
- 模型保留官方简化碰撞网格，但显示程序不执行物理积分，也不预测接触力。

## XENSE 对称滑动

两个传感器直接挂在 `robotiq` 下，滑动连杆坐标轴与 `robotiq` 同向。
原始 STL 的感测面朝 `+Y`；`+Y` 侧的 `xense_1` 网格绕自身原点的 `Z` 轴旋转 180°，
`-Y` 侧的 `xense_2` 保持原朝向，使两侧感测面相向。网格旋转不改变安装原点及滑动轴。
初始平移使用米，网格姿态相对滑动连杆，两个实例共用 `assets/xense.stl`：

| 连杆 | 初始 xyz（m） | 网格 rpy（rad） | 滑动关节 |
| --- | --- | --- | --- |
| `xense_1` | `0 0.0248 0.17455` | `0 0 π` | `xense_slide_1` |
| `xense_2` | `0 -0.0248 0.17455` | `0 0 0` | `xense_slide_2` |

每侧在同一个 link 中配置两个独立的凸包碰撞体，网格不缩放：

- `xense_1_collision` / `xense_2_collision` 使用 `assets/xense_shell.stl`，沿用外观网格的原点和姿态。
- `xense_1_surface_collision` / `xense_2_surface_collision` 使用 `assets/tact_surface.stl`。
  `T_SHELL_SURFACE` 的旋转为单位矩阵，平移为 `(0, 0.00120, -0.01752) m`。
  叠加安装旋转后，接触面相对各自 link 的位置分别为 `(0, -0.00120, -0.01752)`、
  `(0, 0.00120, -0.01752) m`，姿态分别为 `rpy=(0, 0, π)`、`(0, 0, 0)`。

外观继续使用完整 `XENSE.STL`。碰撞网格本身只参与 MuJoCo 几何；触觉输出由随传感器运动的
正交相机采集深度，再交给 Xensim FEM 计算，并不从该碰撞接触力直接换算。
当前外壳 STL 的凸包已退到接触面之后：沿外壳 `+Y` 方向，接触面外表面中心及整个接触面
投影范围内的最小突出量均约 2.00 mm。离线使用半径 1 mm 的球形探针检查两侧各九个位置，
强制几何压入 0.1、0.5、1.0、1.5、1.9、1.99 mm 时仅接触接触面，2.01、2.1 mm 时开始接触外壳。
该检查不代表受力后的真实凝胶形变，凝胶力学尚未验证。
碰撞几何属于显示组 3，外观属于组 2；碰撞是否启用不取决于该组是否显示。

两个关节均沿局部 `+Y` 轴平移。URDF 用 `mimic multiplier="-1"`，MuJoCo 用
`xense_symmetry` 关节等式约束保持 `q2 = -q1`，因此只有一个独立开合量 `q`：

```text
y1 =  0.0248 + q
y2 = -0.0248 - q
x1 = x2 = 0，z1 = z2 = 0.17455    （均相对 robotiq，单位 m）
```

`q=0` 为给定初始位置，正值向外张开，负值向中心闭合。按要求不设置行程限位。
MuJoCo 保留 8 个关节坐标（UR 六轴加两个滑块）和 1 条耦合约束；约束后的独立自由度为 7。
夹爪只有一个位置执行器 `xense_opening`，其控制目标为 `q`（m），没有第二侧独立执行器。
物理积分下的等式约束服从求解器数值容差，含义见 [MuJoCo 关节等式约束](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-joint)。

实机跟随不运行物理积分，不能仅依靠 `mj_forward()` 自动满足约束，因此每次显示更新显式同步第二侧。
默认由 Hand-E 实际宽度驱动开合，`--xense-displacement-mm` 可显式切换为固定显示；均不向夹爪发运动命令。
Python 中可复用以下接口，`model`、`data` 为生成的 MuJoCo 场景及其状态：

```python
import mujoco
from mujoco_sim.ur_mujoco import set_xense_displacement

set_xense_displacement(model, data, -0.005)  # 各向中心移动 5 mm
mujoco.mj_forward(model, data)
```

运动连杆需要正质量和惯量才能编译；XENSE 暂采用每侧 0.1 kg 与均匀包围盒惯量，
位置执行器采用预览增益，均非实测参数。当前模型用于装配和运动学显示，不用于估计夹持力。

## 修改模型

生成脚本固定使用 UR5，无机型或标定文件选择分支。参数直接读取
`models/ur_official/config/ur5/` 中的四个文件：

| 文件 | 修改内容 |
| --- | --- |
| `default_kinematics.yaml` | 连杆之间的平移和旋转 |
| `physical_parameters.yaml` | 质量、重心、惯性和部分网格偏移 |
| `visual_parameters.yaml` | 外观及碰撞网格路径、部分显示偏移 |
| `joint_limits.yaml` | 关节位置、速度、力矩限制 |

`build_ur_mujoco.py` 内的“末端装配入口”将 `robotiq` link 固定到 `tool0`，
安装 joint 的 `xyz` 为零，`rpy=(0, 0, expected_tcp_m_rad[5])`；visual 相对夹爪 link 的 `xyz`、`rpy` 均为零，`scale` 为 `1 1 1`。
这里只复用 UR 配置中纯 Z 轴旋转的角度，不将 TCP 的平移量附加到夹爪网格。Python 调用使用 `build(ur_config: RobotConfig)` 显式传入配置。
源文件 `models/gripper/ROBOTIQ.STL` 的尺寸约为 0.085 × 0.075 × 0.141 m；直接使用其米制坐标，
不居中、不附加 172 mm TCP 偏置。源网格约 115 万个三角面，超过当前 MuJoCo 的 STL 读取上限，
生成时完整转换为 `models/ur5/assets/robotiq.obj`，供 URDF 和 MJCF 共同引用。
修改夹爪安装角时更新 UR 配置；修改固定安装位置（米）时，在上述入口调整 `fixed_joint(..., xyz=...)`。
XENSE 的装配偏置由 `XENSE_OFFSET_Y_M`、`XENSE_OFFSET_Z_M` 维护，接触面相对外壳的平移由 `TACT_SURFACE_OFFSET_M` 维护。
机器人相对固定台子的安装偏航角由 `BASE_YAW_RAD` 维护，单位 rad；修改后同时生成 URDF 与 MJCF。
孔模型在世界坐标系中的位置由 `HOLE_POSITION_WORLD_M` 维护，单位 m；`HOLE_ROLL_RAD` 维护初始局部 X 轴旋转，`HOLE_LOCAL_Z_RAD` 维护随后绕新局部 Z 轴的旋转，单位 rad。生成器按顺序右乘旋转矩阵，再转换为固定关节 `world_hole` 的 URDF rpy。
生成器依赖 MuJoCo 对 URDF `mimic` 的支持，已验证版本为 3.13.0；若未生成耦合约束则直接报错。

修改后从仓库根目录重新生成：

```bash
python -m mujoco_sim.build_ur_mujoco
```

生成会覆盖 `models/ur5/ur5.urdf`、`scene.xml` 和生成的网格。已有原始参数、网格会直接
使用，只有缺失时才从固定官方版本下载。生成完成后重启显示窗口。当前 live 显示不使用
场景中保留的物理执行器。

离线模型测试入口见[测试说明](../tests/README.md#仿真模型)，覆盖固定台子、基座 +45° 安装旋转、Base 系运动学与实际 TCP 显示变换、夹爪与 `tool0` 原点重合及读取 UR 配置的安装旋转、
网格尺寸与原始坐标保留、XENSE 初始偏置、对称滑动及单执行器耦合、实机跟随的模拟接口；不连接硬件。

参考：[UR 标称 DH 参数](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/)、[MuJoCo Python 接口](https://mujoco.readthedocs.io/en/stable/python.html)。

## CAD 整机视觉验证

[`cad_cell/`](cad_cell/README.md) 是独立的离线整机视觉验证入口，不连接设备，也不改变本页的实机跟随入口。它从现有 UR5 场景派生一个独立 `cad_cell/scene.xml`，加入光模块、3×4 个 0.1 mm 间隙接入口、开口朝上的顶面加载机柜、固定俯视 1200×1200 RGB-D 相机和简化的 Hand-E 几何代理，渲染后交给生产 `sl_assembly.cad_grasp` 做定位，并输出 contact sheet、`cell_overview.png` 与 GT 误差统计。

```bash
python -m mujoco_sim.cad_cell.build_scene
MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim --frames 12 --seed 7 --depth-model ideal
```

UR5 与代理夹爪仅作为场景上下文；当前不执行物理抓取、IK 或实机 TCP 传输。传感器可选理想深度、纯 NumPy 高斯退化或线激光误差代理（`--depth-model line_laser`，25° 基线、0.25 mm profile、MuJoCo raycast 遮挡）；三者都不是 D4500 结构光标定模型，线激光也不是真实条纹/三角测量光路。1200×1200 下 `T_error` p95 约 0.14–0.18 mm；2400×2400 ideal 10 帧消融 p95 0.026 mm，说明 1200 的主要限制是 GSD/边缘离散化，但高分辨率消融不等于真实 D4500 验收。接入口内腔 18.1×8.6 mm 与现有模块 10.5 mm 高度的干涉检查见 `cad_cell/README.md` 和 `hole_report.json`。

## Xensim 触觉仿真环境

Xensim 1.0.0 需自行从供应方获取并放入本机 `xensim_assets/`，不随仓库分发。它是 Linux x86_64 / CPython 3.11 二进制包，采用非商业
Binary Runtime License；它不能安装到项目的 Python 3.12 主环境。`ur_mujoco.py` 因此在独立的
`xense-sim` 环境中运行，项目其他 D405、FoundationStereo 和业务流程仍使用 Python 3.12。

首次安装从仓库根目录执行：

```bash
conda create -n xense-sim python=3.11 pip -y
conda activate xense-sim
python -m pip install \
  mujoco==3.13.0 \
  ur-rtde==1.6.5 \
  pyserial==3.5 \
  ./mujoco_sim/xensim_assets/xensim-1.0.0-cp311-cp311-linux_x86_64.whl
python -m pip check
```

实物 XenseSDK 2.2.0 只提供本任务可用的 CPython 3.12 wheel，并约束自己的 NumPy/OpenCV 版本，
不能装入上述环境。按 [Xense 实物采集说明](../xense/README.md#环境)另建 `xense-real`；
主进程会自动发现该环境并启动采集子进程。主入口仍为：

```bash
conda activate xense-sim
python -m mujoco_sim.ur_mujoco
```

运行时由该入口通过 RTDE/Hand-E 实时更新主 UR5 场景。两个随 XENSE link 运动的正交相机生成
接触面深度，经 Xensim 转换后，与两只实物传感器的 SDK 输出共同显示在独立的
`XENSE tactile` 窗口，不叠加或遮挡 MuJoCo 主窗口。触觉窗口固定使用 FEM，因为完整显示要求
marker 和力输出；不再提供只生成 RGB 的 `simple` 入口。

窗口按来源和传感器组织：

```text
REAL S1: IMAGE | DEPTH | MARKER | FORCE    REAL S2: IMAGE | DEPTH | MARKER | FORCE
           F/T resultant                              F/T resultant
SIM  S1: IMAGE | DEPTH | MARKER | FORCE    SIM  S2: IMAGE | DEPTH | MARKER | FORCE
           summed force                               summed force
```

- 实物行的字段、固定量程和显示死区见 [Xense 实时可视化](../xense/README.md#实时可视化)。
- 仿真 `IMAGE` 为 `FemSensor.get_image()` 视触图；`DEPTH` 固定量程 `0–2 mm`，小于 `0.01 mm`
  的值不着色；`MARKER` 为 `get_marker()` 当前坐标减启动帧坐标，单位 mm。
- 仿真 `FORCE` 为 `get_force()` 节点三维力的模长色图和平面分量箭头，固定量程 `0–0.6`，
  小于 `0.001` 的值不显示。面板底部为所有 FEM 节点力向量之和，小于 `0.01` 的分量显示为零。
  Xensim 未提供对应的合力矩和已标定物理力单位，不能与实物数值直接比较。

Xensim 1.0 的当前 FEM 实现将 35×20 个节点力返回为扁平的 `(700, 3)`；显示端读取
`g1-ws.npz` 的 `mesh_shape=[35, 20]` 恢复为 `(35, 20, 3)`。若未来运行时直接返回网格形式也会接受，
其他元素数或分量数则立即报错，不截断或补零。

创建 `TactileView` 时只启动 SDK，不建立参考。`launch_passive()` 成功打开 MuJoCo 主窗口后，入口才调用
`calibrate()`：实物侧以 `calibrateSensor()` 后的下一帧为 SDK 参考；仿真侧以随后第一次 FEM 更新的
marker 坐标为参考。因此启动窗口时应保持两只实物传感器处于期望的基准状态。

默认 10 Hz，可用 `--tactile-hz` 调整。常用实物选项：

| 参数 | 含义 |
| --- | --- |
| `--no-real-tactile` | 不启动 SDK，窗口只显示下方两路 FEM 仿真 |
| `--xense-serials S1 S2` | 明确两只实物传感器和左右面板的顺序；省略时按扫描相机编号排序 |
| `--xense-python PATH` | 指定能导入 `xensesdk` 的解释器；也可设置 `XENSE_PYTHON` |
| `--xense-infer-mode fast\|normal` | SDK 推理模式，默认 `fast` |
| `--no-tactile` | 关闭整个触觉窗口和实物采集 |

当前主场景含固定 HOLE 外观；它未与传感器相交时，仿真两路显示无接触基线；触觉相机不渲染
组 2/3 的机器人自身网格。主入口只向 FEM 传入法向压入深度，尚未传入工件与传感器的相对位姿，
不应将仿真的横向 marker 位移解读为经过验证的摩擦/滑移结果。

Xensim 1.0 固定依赖 `py-imgui-redux`；不要在同一环境中用另一个 `imgui` 分发包覆盖它。
`ur_mujoco.py` 先导入 MuJoCo viewer，再延迟加载 Xensim，以避免 `imgui.glfw` 被误识别为顶层
PyGLFW 而出现 `module 'imgui.glfw' has no attribute '_handle'`。

接口单位边界必须显式换算：MuJoCo 位姿平移和相机深度为 m，`FemSensor.step()` 的深度与位姿平移为 mm；
传入深度以 `< 0` 表示压入。联动示例中的触觉相机位于感测面后 10 mm，因此先计算
`(camera_depth_m - 0.01) * 1000`。触觉相机渲染时关闭 geom group 2/3，避免读到机器人和传感器自身网格。

当前已在本机验证：

- `FemSensor` 的 RGB、差分图、深度、marker、marker 图、力场和距离输出；
- MuJoCo 3.13.0 中普通透视相机与正交触觉相机的米制深度换算；
- 正交相机读到约 9.4986 mm 表面深度，经换算形成约 0.5014 mm 压入后，FEM 输出非零 marker 位移与力场；
- XenseSDK 2.2.0 `fast` 模式同时读取 `OG001973`、`OG001972`，得到 Difference、深度、
  marker、分布力及六维合力/力矩，并跨 Python 3.12/3.11 进程传到显示端；
- 实物在上、仿真在下的四指标面板使用离线测试验证；完整桌面双窗口仍需在本机图形终端观察。

日常实机跟随和双 XENSE 显示统一从 `ur_mujoco.py` 进入，使用本目录
`models/ur5/scene.xml` 的 UR5、Hand-E/XENSE 装配。
