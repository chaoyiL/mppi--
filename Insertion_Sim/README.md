# Insertion_Sim

UR5e 与 Robotiq Hand-E 的 MuJoCo 插装实验台。开局时，插头以宽面平放在桌上，夹爪张开，插座固定在带双列标记的工装上。可在同一物理场景中测试抓取、持件观察、孔前对齐和接触。通过 Python 可直接访问关节、腕部 RGB-D、孔口坐标系和接触对。

![左侧为机械臂与工作台全景，右侧为同一初态的插头、夹爪和插座工装](preview.jpg)

## 快速运行

在解压后的 `Insertion_Sim` 目录执行以下命令。已验证的组合为 Linux x86-64、Python 3.11、MuJoCo 3.3.7。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python sim.py check
```

`check` 无需显示器。它先让插头在重力下落稳，再让腕关节转动 0.05 rad，并将夹爪的单滑块目标从 0.020 m 调到 0.012 m。程序核对实际关节位置和桌面接触，约 0.8 s 仿真时间后打印 `OK`。

### Windows 本机复现（2026-11-23 已验证）

已在 Windows、Python 3.11.14、MuJoCo 3.3.7、NumPy 1.26.4 上运行通过。
默认 Python 3.13 不适合本项目固定的 NumPy 1.26.4，请使用 Python 3.11。
在 `Insertion_Sim` 目录使用 PowerShell：

```powershell
# 已安装 Python 3.11 和 uv 时，首次创建环境：
uv --cache-dir ..\.cache\uv venv --python 3.11 .venv
uv --cache-dir ..\.cache\uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt

# 环境创建后直接执行，无需激活：
.\.venv\Scripts\python.exe sim.py check
.\.venv\Scripts\python.exe reproduce.py
.\.venv\Scripts\python.exe sim.py view
```

也可通过 Python 3.11 的 `venv` 和 `pip install -r requirements-lock.txt` 安装。
`requirements-lock.txt` 保存本次实际安装的全部依赖版本；原始直接依赖仍在 `requirements.txt`。
Windows 使用默认 OpenGL 后端即可，不要照搬 Linux 的 `MUJOCO_GL=egl` 命令。
加载器通过 Python 读取 XML 和 `assets/`，再交给 MuJoCo 内存虚拟文件系统，支持当前含中文的仓库路径。

`reproduce.py` 会检查重置与扰动、三次自检的确定性、10 秒物理稳定性及桌面支撑力、
插入 15 mm 的静态间隙和横向偏移 1 mm 的碰壁行为，并验证双相机 RGB-D、位姿和非方形分辨率内参。
输出位于 `outputs/`：`report.json`、`wrist.npz`、`wrist_rgb.png` 和 `scene.png`。
无 OpenGL 环境可运行 `python reproduce.py --skip-render`；这只验证物理，不表示图像采集通过。

实现检查与本次测量结果见 `REVIEW_zh.txt`。本包没有 MPPI、逆运动学、自动抓取或自动插入控制器；
`check` 与静态几何验证通过，均不代表机械臂已经完成抓取插装任务。

| 要做的事 | 命令 |
| --- | --- |
| 在桌面查看场景并用右侧 Control 面板移动关节 | `python sim.py view` |
| 在 Linux 无窗口环境采集开局时的两路腕部 RGB-D | `MUJOCO_GL=egl python sim.py capture wrist.npz` |

图形窗口需要可用的桌面和 OpenGL 驱动。无显示器的 Linux 主机可使用显卡 EGL 驱动或 Mesa 软件渲染。在同时装有多种驱动的 Ubuntu 主机上，可用 `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl python sim.py capture wrist.npz` 选择已安装的 Mesa 驱动。

## 接入自己的验证程序

在项目目录新建 Python 脚本即可。下面把插头沿世界 X 移动 20 mm，并相对开局绕世界 Z 转动 30°，再给腕关节一个增量目标。每次 `reset` 都回到扫描前的同一关键帧，偏移量只在回合开始时施加。

```python
import mujoco
import numpy as np
from sim import load_scene, reset

model, data = load_scene()
reset(model, data, plug_offset_xy=(0.020, 0.0), plug_yaw_offset_deg=30)
data.actuator("wrist_3").ctrl[0] += 0.05
mujoco.mj_step(model, data, nstep=250)  # 0.5 s
mujoco.mj_forward(model, data)

# 用仿真真值计算验证指标。孔前的轴向值为负，进入孔内后为正。
port = data.site("socket_port")
tip = data.site("free_plug_tip")
tip_in_port = port.xmat.reshape(3, 3).T @ (tip.xpos - port.xpos)
print("横向偏差 mm", np.linalg.norm(tip_in_port[:2]) * 1000)
print("轴向位置 mm", tip_in_port[2] * 1000)
```

- **运动与接触**。仿真步长 2 ms。六个臂关节的位置执行器依次为 `shoulder_pan`、`shoulder_lift`、`elbow`、`wrist_1`、`wrist_2`、`wrist_3`，单位 rad。`gripper` 控制单滑块的位置，单位 m，另一侧由 `finger_sync` 约束同步。原工况中约 −0.015 m 的指令对应空载凝胶面间距 14 mm，夹到物体后的实际开度可由两侧滑块读取。接触对见 `data.contact`，接触力可用 `mujoco.mj_contactForce` 读取。
- **观测**。`sl_sensor` 用于看抓取区域和手中工件；`sl_sensor_orthogonal` 沿用历史名称，当前支架将它朝向装配前方。`capture` 输出两路 512 × 512 的 `*_rgb`、`*_depth_m`、`*_K` 和 `*_T_world_camera`，共用时间戳 `time_s`。深度来自 MuJoCo 渲染，数值为沿光轴的米数。相机内参按实际渲染分辨率和视场角计算；外参将相机坐标（右、下、前）变换到世界坐标。连续采集可复用一个 `mujoco.Renderer`，每步调用 `sim.capture_rgbd(model, data, renderer)`。
- **坐标与初态**。世界 Z 朝上，平移单位为 m，MJCF 四元数顺序为 `w x y z`。名义插头中心为 (0.310, 0.070, 0.22285) m，长轴相对世界 +X 偏航 15°，银灰头指向工件局部 +Z。孔口中心为 (0.335, 0.2125, 0.3005) m，孔口局部 +Z 沿世界 +Y 指向孔内。直接使用 MuJoCo 时，调用 `mj_resetDataKeyframe(model, data, model.key("experiment_start").id)`、`mj_forward(model, data)` 即可复现开局关节位置和控制目标。

## 工件与工装

| 部件 | 名义几何与建模方式 |
| --- | --- |
| 插头 | 100 × 17.5 × 5.5 mm，质量 20 g。银灰头长 75 mm，绿尾长 25 mm。两段外观共用一个自由刚体和一个碰撞盒。 |
| 插座 | 外壳长 50 mm、宽 30 mm，入口净截面 18 × 6 mm。侧壁、顶底壁和背壁均参与碰撞。 |
| 标记板 | 80 × 100 × 4 mm。两列各 9 个标记，列间距 60 mm，同列中心距 10 mm。50 mm 名义孔深跨 6 个中心、5 个间隔。 |
| 夹爪 | 两侧凝胶面与夹指同色，各为 19.4 × 22 × 6 mm。由 MuJoCo 计算接触和摩擦，凝胶块采用刚性接触几何。 |

这些尺寸取自工程照片的近似建模。验证装配间隙时，可先检查一个简单工况：两工件坐标轴对齐，插头尖端位于孔内 15 mm。名义场景下，居中时插头与孔壁无接触，沿孔口局部 +X 偏移 1 mm 后会与 `socket_wall_1` 接触。此项只检查静态几何配合。原抓取与对齐实验的验收终点在孔前约 30 mm；接触插入的控制器与成功判据由使用方的实验定义。

## 文件与修改入口

| 文件 | 用途 |
| --- | --- |
| `scene.xml`、`assets/` | 可独立加载的 MJCF，包含机器人、工装、执行器、两路相机、开局关键帧以及引用的 OBJ/MTL。 |
| `sim.py`、`requirements.txt` | 初始化、物理自检、交互查看与腕部采样。 |
| `NOTICE.md` | 机器人网格与场景来源。 |

改孔径时，在 `scene.xml` 中同时调整 `socket_wall_*` 碰撞盒与对应的 `compact_socket_visual_*` 外观。移动整套插座时，将 `inspection_workpiece` 和蓝色底座 `insertion_fixture` 施加同一个刚体变换，标记板会随插座移动。改插头时，同步调整 `free_plug_surface`、头尾外观、惯量和尖端 `free_plug_tip`。MJCF 的 box `size` 使用半尺寸。

本包取自 RoboRSI1021 工程实验的名义工况（原始场景 SHA-256 为 `bc241ce755cd032c71399168a1cc88d0b5b8efb3328aa36c04b21b32f433d2e2`）。网格路径已改为包内相对路径；关键帧保存原初始化程序求得的姿态及位置伺服目标。
