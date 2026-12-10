# MuJoCo CAD 整机视觉验证

本目录是 **离线视觉验证**，不是实机跟随，也不追求可复现的 UR5 + Hand-E 物理抓取：

```text
UR5（场景上下文，可由自由相机隐藏）
+ 简化 Hand-E 代理（仅几何/碰撞，未做抓取闭环）
+ 光模块（body/tab）
+ 顶面加载机柜：3×4 个 0.1 mm 间隙接入口（开口朝上）
+ 固定俯视 1200×1200 RGB-D/seg 相机
+ 线激光轮廓仪代理（可选；同一相机深度通道，25° 基线、0.25 mm profile）
→ MuJoCo 渲染 → 传感器退化 → 生产 sl_assembly.cad_grasp 定位 → GT 指标/拼图
```

UR5 与代理指保留在场景中是为了让坐标、台面和未来插入阶段有统一载体；
当前入口不执行 `mj_step` 物理抓取、不做 IK、不连接 RTDE/Hand-E。需要物理抓取时
另立实验，不要把本目录的静态指块当作生产 Hand-E 的接触模型。

## 运行

从仓库根目录、`codebase` 环境（Python 3.12）运行：

```bash
# 首次或场景/资产改动后重新生成 scene.xml
python -m mujoco_sim.cad_cell.build_scene

# 12 帧理想深度：RGB/depth/valid 拼图 + GT/估计叠加
MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim \
  --frames 12 --seed 7 --depth-model ideal --sheet-frames 6 \
  --out runs/cad_cell/ideal12

# 30 帧高斯退化 nominal / stress
MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim \
  --frames 30 --seed 7 --depth-model gaussian --profile nominal \
  --out runs/cad_cell/gaussian_nominal30
MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim \
  --frames 30 --seed 7 --depth-model gaussian --profile stress \
  --out runs/cad_cell/gaussian_stress30

# 12 帧线激光 nominal（默认逐行扫描、线性补 profile 间隙、开启遮挡）
MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim \
  --frames 12 --seed 7 --depth-model line_laser --profile nominal \
  --scan-axis y --scan-fill linear --out runs/cad_cell/line_laser_nominal12

# 2400×2400 分辨率消融：验证 1200 下的 T_error 主要来自 GSD/边缘离散化
MUJOCO_GL=egl python -m mujoco_sim.cad_cell.sim \
  --frames 10 --seed 7 --frame-size 2400 --depth-model ideal \
  --out runs/cad_cell/ideal2400_10 --no-contact-sheet --save-mode failures
```

无图形桌面时用 `MUJOCO_GL=egl`；`sim.py` 在 import 时设置该默认值，但显式设置更稳。
输出目录包含：

| 文件 | 内容 |
|---|---|
| `rows.json` | 每帧 GT/估计位姿、`e_n/e_t/e_z`、IoU、inlier、RMSE、拒绝原因 |
| `summary.json` | accepted 率、target 观测率、`e_n` p50/p95/max、>0.2 mm 错误接受、按 yaw/profile 分箱 |
| `contact_sheet.png` | 最多 `--sheet-frames` 帧的 RGB/depth/valid 三联图；黄线=GT seam，蓝十字=GT TCP，绿/红十字=估计/GT |
| `cell_overview.png` | 自由相机视图，显示模块 + 3×4 接入口机柜；隐藏机器人/夹爪组 |
| `hole_report.json` | 单个端口内腔尺寸、机柜矩阵/灰色顶板参数、模块宽度/高度间隙与干涉结论 |
| `summary.json` 的线激光字段 | `shadow_fraction`、`dropout_fraction`、`mixed_fraction`、`scan_pitch_px`、`profiles_per_pixel` 等 |
| `frame_*.npz` / `rgb_*.png` | 按 `--save-mode first/all/failures` 保存的 RGBDFrame |

常用参数：

| 参数 | 含义 |
|---|---|
| `--frames` | 帧数；每帧随机 yaw ∈ [0,360°) 与 Base XY ±`--jitter-mm` |
| `--yaw-deg` | 固定 yaw，便于单帧视觉核对 |
| `--depth-model ideal\|gaussian\|line_laser` | 理想深度 / 纯 NumPy 高斯退化 / 线激光代理 |
| `--scan-axis y\|x` | 线激光扫描方向；`y`=光条沿图像 x、逐行扫描 |
| `--scan-fill linear\|holes` | 线激光 profile 间隙线性补齐 / 保留空洞 |
| `--laser-side -1\|1` | 线激光器相对相机的基线方向 |
| `--triangulation-angle-deg` | 相机光轴与激光平面的夹角，默认 25° |
| `--no-laser-shadow` | 关闭线激光遮挡 raycast（仅对比/快速测试） |
| `--profile nominal\|stress` | 高斯退化的噪声/空洞/飞点/边缘缺失档位 |
| `--sheet-frames` | contact sheet 最多帧数，默认 6；0 表示空 |
| `--frame-size` | 方形离屏分辨率，默认 1200；D4500 类消融可用 2048/2400 |
| `--save-mode` | `first`（默认，前 3 帧）、`all`、`failures` |
| `--no-contact-sheet` | 不渲染 contact sheet / overview（测试用） |
| `--rebuild` | 运行前重新生成 `scene.xml` |

## 坐标与场景

- `world` 与现有 `mujoco_sim/models/ur5/scene.xml` 相同：`base_link` 在
  `(0, 0, 0.025) m`，绕世界 +Z 旋转 +45°；台面顶面 `z=0.025 m`。
- 模块 part 系与 CAD 一致：body bbox 的 x/y 中心、底面 z=0；名义 Base 位姿
  `(0, -0.30, 0) m`，即世界约 `(0.2121, -0.2121, 0.025) m`。
- 机柜 `cad_cabinet` 固定在台面 `(0.30, -0.47, 0.025) m` 的 body 原点，宽
  180 mm、深 100 mm、高 160 mm；前表面 `y=-0.42 m`、后表面 `y=-0.52 m`。
  3 列 × 4 行接入口，列距 28 mm、行距 24 mm，开口朝 **+Z（朝上）**。
- 机柜顶面是 **灰色顶板**（厚 3 mm，上表面 `z=0.185 m`），由外框和横/竖筋
  填满到每个端口边界，形成 12 个 18.5×9.0 mm 矩形开口；端口外壁穿过开口，
  端口开口比顶面低 **1.5 mm**，因此端口是 **嵌在顶板里** 而不是浮在板上。
  每个端口复用 18.5×9.0×60 mm 的孔网格，向下伸入柜体 60 mm；仅外观、无碰撞。
  顶板的纵向筋按端口行拆段，避免与横向筋在行列交叉处重叠——重叠会在
  共面顶面上产生 z-fighting，显示成白色十字/方块。
- 机柜是 **顶面加载**：从上前方看能看到 3×4 个朝上的开口；正面是灰色柜门/墙板，
  不显示开口。
- 扫描相机固定在模块本体中心上方 `0.353 m`，`quat=(1,0,0,0)`，`fovy≈24.19°`，
  1200×1200、`fx=2800`。`fovy` 在 MJCF 中始终是**度**，不受
  `compiler angle="radian"` 影响；生成器把 `constants.FOVY_RAD` 显式换算为度。
- 相机对准本体中心时会裁掉拉环末端约 9 mm，但实测 8/8 个 yaw 都能定位；
  对准“本体+拉环整体中心”会让拉环完全可见，却在 135°/225° 产生 180° 端别错误。
  因此扫描相机固定在本体中心，完整模块+机柜由 `cell_overview.png` 的自由相机展示。
- 线激光器是**虚拟传感器**，不建实体外观：原点 = 相机光学原点在 Base 系
  `+X` 方向偏移 `b = 0.353·tan(25°) ≈ 0.1646 m`，与相机同高；扫描轴为图像
  `v`（`scan_axis='y'`），profile 间距 0.25 mm、光条方向 0.126 mm/px。

所有 `T_A_B` 表示把 B 系坐标变换到 A 系；跨模块几何统一用米/弧度。
`assets/cad_grasp.json` 的 workspace 已收紧到 Base `x±0.10 m`、`y=-0.40…-0.20 m`、
`z=-0.02…0.08 m`，覆盖模块 ±6 mm 平移和 7.8 mm 指边偏移；它同时充当
“相机 FOV 内”的粗检查，而不是把 ±0.6 m 的机器人可达空间当成视觉范围。

## 资产

| 文件 | 来源/说明 |
|---|---|
| `assets/module_merged.stl` | 现有光模块 CAD（body 18×78×10.5 mm + tab 18×45×10.5 mm） |
| `assets/module_body.stl` / `module_tab.stl` | 从上面拆分，保留米制原点 |
| `assets/hole.stl` | 用户提供的 `光模块插入孔-0.1mm间隙.STEP` 转网格；在机柜上实例化为 12 个端口，仅外观 |
| `assets/cad_model/` | 生产 `cad_grasp` 的 0.25 mm 采样模型 |
| `assets/target.json` / `finger.json` | seam 目标与指边参数（复用当前生产规格） |
| `assets/cad_grasp.json` | 整机工作空间/`support_z_m=0`/输出路径 |

`build_scene.py` 只从现有 UR5 场景读取机器人链，不复制/覆盖 UR5 资产；模块/机柜
端口网格从本目录 `assets/` 读取，不依赖 `temp/`。

## 场景生成与代理夹爪

`build_scene.py` 用 ElementTree 修改现有 UR5 MJCF：

1. 删除 `robotiq`/`xense_1`/`xense_2` 子树、`xense_opening` 执行器和
   `xense_symmetry` equality；删除旧 `hole` 外观与 keyframe。
2. 保留 J1–J6 position 执行器、`option`、台子/地面、`tcp_actual` mocap。
3. 在 `tool0` 下新增 `hande_proxy` body（原点即 `tcp_proxy` site），两片
   box 平行指沿 TCP 局部 X 闭合；`hande_finger_1/2` 用 equality `q2=-q1`，
   一个 `hande_opening` position actuator。全开 46 mm，q≈0.014 m 时内表面
   间距 18 mm。
4. 新增 `cad_cell_table`（1×1 m 平面，z=0.025）、`module` freejoint
   （视觉网格 + body/tab 两个 box 碰撞）、`cad_cabinet`（后面板/上下左右边框 +
   3×4 端口 mesh）和 `scan_camera`。
5. `_validate` 检查 `nq=15`（6 UR + 2 指 + 7 freejoint）、`nu=7`、
   keyframe 长度、已删除 body、必需 body/site/camera/台面，以及 12 个
   `cabinet_port_r*_c*` geom 全部存在。

质量/惯量/摩擦是代理假设，不是实测：模块 30 g、指块 9 g、指面摩擦 1.0、
台面摩擦 0.8，`condim=4`。**物理抓取未验证**。

## 传感器

`sensor.py` 只做 MuJoCo 离屏渲染 → 生产 `RGBDFrame`：

- 每帧 `mj_forward` → `update_scene(camera="scan_camera")` → RGB /
  segmentation / depth；depth 单位是相机 z 的米，不是归一化深度。
- gid：`cad_cell_table`=0、`module_body_visual`=1、`module_tab_visual`=2，
  其他（机器人/机柜/地面）=255；valid 只保留 gid 0/1/2 且 `0<depth<2 m`。
- `depth_model=ideal`：只搬运深度。
- `K` 的主点用 `(W-1)/2=(599.5)`，与 MuJoCo 像素中心 `u+0.5` 一致；
  用 `W/2=600` 会引入约 0.5 px（0.353 m 处约 63 µm）的系统偏差。
- `depth_model=gaussian`：轴向 σ（nominal 30–80 µm / stress 50–200 µm）、
  0.1 mm 量化、随机空洞、飞点、gid 边缘随机缺失，另加 RGB 增益/轻噪声；
  全部由传入的 `numpy.random.Generator` 驱动，同 seed 逐位可复现。
- `depth_model=line_laser`：`line_laser.py` 在理想深度上叠加线激光轮廓仪的
  误差代理。RGB 仍来自同一俯视相机（激光分时关闭），所以色边 target 仍可用；
  深度/valid 是线激光通道。

### 线激光代理 `line_laser.py`

- 三角测量：基线 `b=wd·tan(25°)=0.1646 m`，`wd=0.353 m`；轴向灵敏度
  `σ_z=z²/(b·f)·σ_px·material/cos_i^1.5`，再加散斑、低频漂移、逐 profile
  偏置、纹波，沿相机 z 叠加。
- 遮挡：从激光原点向每个相机可见点发 `mj_multiRay`（Base→world 只转换一次），
  只命中 **geom group 0** 的台面/视觉网格，不命中机器人组 2 和碰撞包络盒组 3；
  模块必须用**精确视觉三角面**，碰撞 box 顶面比 CAD 高约 1 mm，会产生假阴影。
  零法向（图像边框/深度断裂）表示“未知”，不当作背向激光。
- 扫描：`scan_axis='y'` 时光条沿图像 x、逐 profile 沿 v 扫描；
  0.25 mm profile 间距（约 1.98 px）、0.126 mm 横向采样、亚像素抖动、
  足迹、曝光运动、尺度误差、整 profile 丢失；`scan_fill=linear` 只在相邻
  profile 深度差小于光条宽度对应阈值时插值。填充后会重新屏蔽真实阴影，
  避免把平桌面阴影插成伪造测量。
- 误差/空洞：入射/观察角软 dropout、连续空洞、随机 dropout、gid/深度边缘
  缺失、边缘混合、ghost；nominal 量化 1 µm，stress 2 µm。所有随机量只来自
  传入的 `numpy.random.Generator`，同 seed 逐位复现。
- 这是**点光源 + 深度图误差代理**，不是真实激光平面/fan，也不是 D4500：
  没有条纹图像/质心提取、相位/解包裹/16 帧平均、真实投影-相机标定、
  散斑光学或多路径。只能做相对消融，不能当实机传感器验收。
- 帧耗时约 2–3 s（1200×1200；大部分是 NumPy 噪声场/法向，raycast 约 0.4 s）。

## 定位与视觉验证

每帧用生产 `sl_assembly.cad_grasp.localize` 跑完整流程（RANSAC 台面、
高度带、连通域、粗/精位姿、seam 目标、抓取几何、质量门禁），再与 MuJoCo
GT 比较：

- `T_base_part`、`T_base_tcp_grasp` 来自 `data.body('module')` 和
  `build_grasp`；GT 与估计都在 Base 系比较。
- `e_n/e_t/e_z` 由 GT 的 **target/seam 原点**沿 seam 法向/切向分解，不用算法
  自报的 residual；**不能**用 `T_base_tcp_grasp` 计算，因为生产 `build_grasp`
  按 finger.json 有意把 TCP 放在 seam 后方 7.8 mm，会把指边偏移误计成 7.8 mm。
- `preprocess()` 现在把 `frame.K[0,0]` 传给 `_grid_normals`；1200×1200/fx=2800
  的 GSD 约 0.126 mm，走 ±2 邻点法向，和 `benchmark_mujoco` 的路径一致。
- 统计 accepted 率、target 观测率、`e_n` p50/p95/max、`T_error`、
  旋转误差、拒绝原因、按 yaw/profile 分箱；单独统计 >0.2 mm 的错误接受。

当前实测（seed 7，每场景 10–30 帧，**不能作认证**）：

| 场景 | accepted | target any | `\|e_n\|` p50/p95/max (µm) | `T_error` p50/p95 (mm) | rot p95 | >200 µm 错误接受 |
|---|---:|---:|---:|---:|---:|---:|
| ideal 12 帧 | 12/12 | 12/12 | 12.4 / 22.2 / 29.9 | 0.023 / 0.136 | 0.039° | 0 |
| gaussian nominal 30 帧 | 30/30 | 30/30 | 13.2 / 17.0 / 33.2 | 0.037 / 0.153 | 0.038° | 0 |
| gaussian stress 30 帧 | 18/30 | 30/30 | 13.7 / 15.6 / 16.0 | 0.214 / 0.237 | 0.259° | 0 |
| line laser nominal 12 帧 | 12/12 | 12/12 | 12.5 / 22.3 / 27.9 | 0.110 / 0.180 | 0.150° | 0 |
| ideal 2400×2400 10 帧 | 10/10 | 10/10 | 4.9 / 6.8 / 7.1 | 0.018 / 0.026 | 0.032° | 0 |

- ideal 与 nominal 的 seam 误差远低于 0.2 mm，但 `T_error` p95 约 0.14–0.15 mm，
  未达到 handoff Phase 0 的 `T_error<0.1 mm`；不要把 `e_n` 达标当成整机
  0.1 mm 验收。
- 线激光 12 帧 12/12 accepted、target 12/12、`|e_n|` p95 22.3 µm；`T_error`
  p95 0.180 mm，比 ideal 差约 0.04 mm，仍来自生产 localizer 的粗位姿/顶面
  平面约束，而不是 seam 法向。线激光深度在 0.126 mm/px 下增加约 20–30 µm
  轴向噪声，未见 >0.2 mm 的错误接受。
- 2400×2400 ideal 10 帧（随机 yaw）的 `T_error` p95 0.026 mm、max 0.029 mm，
  达到 handoff Phase 0 的 `<0.1 mm`；同 seed/同一批 yaw 在 1200 下 p95 约
  0.14 mm，说明 1200 的主要限制是 **GSD/边缘离散化**，不是 seam 法向或 CAD
  模型。2400 是分辨率消融，不等于真实 D4500（2448×2048、倾斜、标定）验收。
- stress 的 12 个拒绝全部是 `HIGH_RMSE`（候选 `e_n` 仍约 15 µm、`T_error`
  约 0.2 mm），属于保守门禁，不是 seam 错位；target any 仍 30/30。
- 当前没有 >0.2 mm 的错误接受；但 30 帧不足以给 P95/P99 置信区间。

## 接入口几何检查

`hole.py` 直接读 `assets/hole.stl` 与 `assets/module_merged.stl`，检查**单个端口**；机柜上 12 个端口复用同一网格：

- 单个端口外形 18.5×9.0×60 mm，壁厚 0.2 mm，内腔 18.1×8.6×59.5 mm；
  机柜上以 3×4 矩阵复用该网格；
- 现有模块宽 18.0 mm、高 10.5 mm；
- 宽度方向总间隙约 0.1 mm（**宽度可入**），但高度方向现有模块比端口内高
  1.9 mm（**按该网格整段插入会干涉**）。

这不是定位结果，也不影响渲染；它提醒：该端口可能对应另一个模块变体/插入
截面，实机插入前必须确认模块型号与插入姿态。`sim.py` 每次运行都会写
`hole_report.json`；机柜矩阵只改变端口数量与布局，不改变单个端口的静态结论。

## 测试

```bash
MUJOCO_GL=egl python -m unittest tests.mujoco_sim.test_cad_cell_scene -v
MUJOCO_GL=egl python -m unittest tests.mujoco_sim.test_cad_cell_sensor -v
MUJOCO_GL=egl python -m unittest tests.mujoco_sim.test_cad_cell_evaluate -v
MUJOCO_GL=egl python -m unittest tests.mujoco_sim.test_cad_cell_sim -v
MUJOCO_GL=egl python -m unittest tests.mujoco_sim.test_cad_cell_line_laser -v
MUJOCO_GL=egl python -m unittest discover -s tests/mujoco_sim -t . -v
```

默认不连接硬件；`test_cad_cell_sim.py` 使用临时输出目录，跑 1–2 帧理想/高斯深度，
验证 accepted、target、同 seed 复现、0°/180° 端别和接入口报告。
`test_cad_cell_line_laser.py` 验证线激光同 seed 复现、量化、阴影上界、
`preprocess` 单连通域、nominal 帧 localize accepted，以及 CLI 接入。

## 未验证/边界

- 物理抓取、Hand-E 真实指面/力/开度、IK、接触摩擦、抬升：**未实现/未验证**。
- 代理 TCP 是**运动学抽象**：`hande_proxy` 距 `tool0` 仅 50 mm，不对应实机
  Hand-E/UR 配置的 175.6 mm + 13° 安装；不要把本场景的 qpos 直接传给实机，
  也不要用 `tool0` 代替 `tcp_proxy`。若未来做物理抓取，应先把代理改成实机
  尺寸或明确只通过 RTDE TCP 位姿传输。
- 俯视相机没有碰撞体，且不模拟真实 D4500 机身；当前不做抓取下降，故没有
  相机-夹爪/腕部干涉检查。0.353 m/24.19° 的扫描视场约 151 mm，看不到
  台面另一侧的接入口机柜；机柜由 `cell_overview.png` 的自由相机单独展示，
  插入需要另加传感器或改安装。
- 模块惯性与 tab 碰撞是 box 代理：tab 按 18×45×10.5 mm 实心盒参与碰撞，
  比实际开口拉环重；当前只做静态视觉/定位，不据此评估抬升俯仰或滑移。
- D4500 结构光（相位/解包裹/16 帧平均）、真实金属反射/多路径/散斑光学：
  **未实现**；高斯和线激光都只是合成误差代理。
- 线激光是**点光源 + 相机深度误差代理**，不是真实激光平面/fan，也没有
  条纹图像质心提取、投影-相机标定或真实三角测量光路；只能做相对消融。
- 1200×1200 下 `T_error` p95 在 ideal/gaussian/line laser 约 0.14–0.18 mm，
  **未达到** handoff Phase 0 的 `<0.1 mm`；2400×2400 ideal 消融 p95 0.027 mm。
  不要把 2400 消融当成真实 D4500 验收，也不要用 seam `e_n` 替代整机位姿。
- 手眼标定、真实相机内参、22° 倾斜、真实工作距离：当前是固定俯视合成相机。
- 机柜与模块的配合：每个端口内高 8.6 mm、内宽 18.1 mm；现有模块高度
  10.5 mm，仍存在 1.9 mm 高度干涉。需要确认端口对应的模块型号/插入截面。
- 0.2 mm 是合成 GT 误差统计，不是实机精度认证；30 帧也不足以给 P95/P99 置信区间。
