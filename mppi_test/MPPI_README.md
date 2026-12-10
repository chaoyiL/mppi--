# 六自由度 TCP 的 MPPI 实验

`mppi.py` 控制两指指尖之间的 TCP。两块夹爪从指尖平面向后延伸，object 向前伸出，三者作为刚体一起运动。夹爪与障碍采用体积软惩罚，object 与障碍以及整套夹具与墙采用硬约束。

## 运行与回放

在 `D:\Projects\mppi测试` 下运行，不需要安装新的依赖：

```powershell
# 计算并显示随机初态的规划过程；计算速度取决于 CPU
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\mppi.py view --seed 7

# 无窗口运行十组随机初态；种子为 0～9
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\mppi.py run --seed 0 --episodes 10

# 按仿真时间连续回放已保存的路径，循环播放，Esc 退出
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\mppi.py replay mppi_test\outputs\mppi_block36_batch10\seed_0002\trajectory.npz
```

`view` 显示实际优化计算过程，可能慢于实时；`replay` 不重新计算，可平滑查看轨迹。回放速度可以通过 `--speed 0.5` 或 `--speed 2` 调整。`run --skip-render` 可以跳过 PNG 渲染，但仍保存轨迹和报告。

可使用 `replay_gif.py` 将保存的五组轨迹拼为同视角、同仿真时钟的循环 GIF。编码需要一个安装了 Pillow 的 Python。省略 `--seeds` 时，优先选成功且初态差异较大的回合。

```powershell
$pillowPython = python -c "import sys, PIL; print(sys.executable)"
$batch = 'mppi_test\outputs\mppi_block36_batch10'
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\replay_gif.py $batch (Join-Path $batch 'five_trajectory_replays.gif') --encoder-python $pillowPython
```

场景尺寸继续在 `config.json` 中设置；规划参数在 `mppi_config.json` 中设置。可用 `--config`、`--planner-config`、`--output` 选择其他文件和输出目录。

## 固定始末位姿的整条轨迹优化

`trajectory_opt.py` 将 TCP 的初始位置和姿态、目标位置和姿态固定下来。首先连接两点，按最短旋转插值姿态，再检查扫掠碰撞。直线受阻时优先沿原来的平面方向前进，只在受阻附近抬升，并按需要提前对齐姿态。沿整条初始轨迹统一安排起步和减速，绕行转折处可以连续通过。直线修正无法满足硬约束时，再尝试分段路点。求解器调整中间位姿和执行步数，保留搜索中代价最低的可行解，然后通过 `step_twist` 连续执行一次。

启用 UR5 时，初始化候选、轨迹变分和时长重采样都要通过连续 IK 检查。每条候选从同一组初始关节角出发，以不超过 20 ms 的时间间隔跟踪 TCP。每个采样点以上一关节解为初值。解必须处于模型关节限位内，每个关节的原始角度差除以采样间隔不得超过 URDF 中的速度上限。任一采样点失败时淘汰整条候选。IK 是硬约束，原有代价及权重继续使用。生成仿真初态时，优先选离限位更远的等价角度。

TCP 线速度与角速度上限默认分别为 30 mm/s 和 1.5 rad/s。每步按位置差和最短旋转计算速度，同时检查相邻指令的加速度、整套夹具与墙的净空、object 与障碍的净空。起点和终点各保留两个零速度控制步。默认沿用夹爪侵入体积分数、路径长度、控制 jerk 三项权重，目标误差从代价中移除。局部搜索从已有绕行路线出发，求得的是给定搜索预算内的可行解。

```powershell
# 采用 config.json 中的固定初态，限速单位为 m/s 和 rad/s
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\trajectory_opt.py --max-linear-speed 0.03 --max-angular-speed 1.5

# 每回合先采样一个六自由度初态，再将该位姿固定
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\trajectory_opt.py --randomize --seed 0 --episodes 10 --output mppi_test\outputs\trajectory_opt_straight_seed_batch10

.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\verify_experiment.py mppi_test\outputs\trajectory_opt_straight_seed_batch10
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\mppi.py replay mppi_test\outputs\trajectory_opt_straight_seed\seed_0000\trajectory.npz
```

`report.json` 记录初始轨迹策略和长度、优化前后的代价分解、实测速度和终点误差。`--rounds` 与 `--samples` 可以调整搜索预算。固定终点的建模参见 [MIT Underactuated Robotics 的轨迹优化章节](https://underactuated.mit.edu/trajopt.html)。

启用 IK 时，`report.json` 还记录 IK 检查与拒绝次数、各关节速度峰值及上限。`trajectory.npz` 保存 `ik_joint_positions_rad` 与 `ik_times`，便于按执行记录回放。验证脚本直接对保存的关节角做正运动学，并检查各采样点的 TCP 对齐、关节限位及关节速度。

## MPPI 的实现

控制向量为世界坐标系的 `[vx, vy, vz, wx, wy, wz]`，前三维单位 m/s，后三维 rad/s。TCP 位置用线速度积分，姿态用旋转向量指数映射左乘四元数。预测模型与 `sim.py` 的 `step_twist` 一致，旋转中心始终为所选端面的 TCP。

每个控制周期按以下过程工作：

1. 在当前控制序列附近采样 192 条带噪声的候选序列，每条预测 36 步，每步 0.08 s。
2. 批量滚动预测每条候选的六自由度位姿，累计目标误差、相交体积、路径长度和控制变化代价。
3. 违反整套夹具与墙、或 object 与障碍净空的候选权重设为零。
4. 用 `exp(-(J - Jmin)/temperature)` 归一化得到权重，以加权平均更新控制序列。
5. 完成两轮采样更新后锁定通过整段硬约束检查的序列，连续执行 36 步。段末检查是否到达并停稳，若还未完成则从段末位姿规划下一段。

`horizon` 和 `execution_steps` 均为 36，每段对应 2.88 s 仿真时间。段内逐步检查碰撞，检测到不安全动作时终止本回合。若没有通过整段检查的候选，同样终止。执行预算不足一整段时结束本轮实验。旧实验快照缺少 `execution_steps` 时，按每次规划执行 1 步运行。

采样使用相邻时刻相关噪声、正负成对噪声和限速限加速度。直线受阻时，将通过几何检查的上方绕行路线作为一个候选，先抬升和对齐，再在目标上方下降。加权序列会重新检查，必要时选择可行候选或保持当前位置。

## 六自由度随机初态

每回合对 `config.json` 的初始 TCP 位置独立加均匀扰动：

- X：±25 mm。
- Y：±30 mm。
- Z：±20 mm。

旋转从 SO(3) 均匀随机采样。初始化拒绝夹具碰墙、object 碰障碍或夹具低于 `spawn_min_z=1 mm` 的样本。初始夹爪与障碍相交是允许的，体积会计入报告。

同一场景、参数和种子产生相同初态和采样序列。每回合保存实际使用的场景和规划参数，回放使用该快照。

## 代价与硬约束

打分只使用以下四项，权重在 `mppi_config.json` 的 `weights` 中设置。

| 项目 | 默认权重 | 计量方式 |
| --- | ---: | --- |
| 目标位姿 | 1.0 | 按步累计位置误差除以 2 mm、最短旋转角除以 0.1 rad 后的联合二范数 |
| 夹爪侵入 | 100 | 按时间累计两块夹爪与障碍的相交体积占夹爪总体积的比例 |
| 路径长度 | 0.8 | 累计 TCP 平移长度与等效旋转长度，1 rad 折合 7.5 mm，总长度按 40 mm 归一化 |
| 加加速度 | 0.45 | 用最近两步执行速度计算预测边界的加速度变化，累计归一化速度二阶差分的平方和 |

目标位姿项覆盖整个预测窗口。同一个误差项的时间权重线性递增，平均为 1，使搜索可以先绕行再接近目标。到达容差为 **0.25 mm、1°**。到达时还要求最近两个控制周期的线速度均不超过 **0.7 mm/s**，角速度均不超过 **0.025 rad/s**。

软障碍项为：

`overlap_volume_fraction × integral(sum(V(gripper_i ∩ obstacle)) / sum(V(gripper_i)), dt)`

当前权重为 100。软惩罚随相交体积增加。纯贴面接触的精确体积为零，检测到接触时按 `gripper_contact_floor_mm3` 施加至少等效 0.1 mm³ 的软惩罚。默认目标处两侧夹爪合计相交约 545 mm³。

预测阶段在障碍内使用带体积权重的采样单元和 0.3 mm 的边界平滑。在每个控制间隔的中点和终点估计相交体积分数。`volume_grid[2]` 控制夹爪模式下的高度采样密度。

执行结果另外用**精确凸体裁切体积**复核：将长方体分别裁切到 U 形区域的两个直棱柱及半圆凸分段中，并将不重叠的分段体积相加。此体积相对于渲染的分段圆弧几何是精确的。沿运动区间还以不大于 0.25 mm 平移或 1° 转角的间隔复核，因此报告中的最大软相交体积是高密度时间采样结果，并非连续时间最大值的数学保证。

墙约束检查 object 与两块 gripper 的连续扫掠，最小间距为 1 mm。Object 与障碍的扫掠检查结合分离轴与角点最大位移上界，默认净空为 0.05 mm。加权后的动作还会在执行前复查这两项约束。

加加速度惩罚约束加速度在滚动预测之间的变化。线速度上限为 30 mm/s，角速度上限为 1.5 rad/s，线加速度上限为 0.15 m/s²，角加速度上限为 6 rad/s²。安全紧急保持优先，报告会记录发生次数。预测模型在每步内使用恒定速度，位姿连续。

## 输出与判断方法

36 步一段的实验位于 `outputs/mppi_block36_batch10/seed_XXXX/`。每次规划执行 1 步的平滑对照位于 `outputs/mppi_smooth_batch10/`。新实验的输出路径可用 `--output` 指定。

| 文件 | 内容 |
| --- | --- |
| `base_scene_config.json` | 扰动前的场景，用于重新计算同一随机实验 |
| `scene_config.json`、`planner_config.json` | 实际随机初态和有效参数（含本回合种子）快照 |
| `trajectory.npz` | TCP 位姿、动作、时间、精确相交体积、墙间距、规划起始步索引和规划耗时 |
| `trace.csv` | 位姿、体积和墙间距的文本表格，单位写在列名中 |
| `report.json` | 到达结果、长度、平滑性、墙约束和软相交指标 |
| `optimizer_log.json` | 每步的段编号、段内偏移、是否重新规划，以及本段的候选统计 |
| `path_top.png`、`path_perspective.png`、`path_preview.png` | 紫色 TCP 轨迹，橙色物体显示最终位姿 |

36 步一段实验的[汇总](outputs/mppi_block36_batch10/summary.json)和[五轨迹 GIF](outputs/mppi_block36_batch10/five_trajectory_replays.gif)位于同一目录。主要指标如下。

- `success`：位置和姿态是否同时达到容差；失败不会记成成功。
- `planning_calls`、`plan_start_steps`：本回合实际规划次数及起始步索引。
- `all_wall_sweeps_certified`：实际执行的每段运动是否全部通过连续墙约束检查。
- `all_object_obstacle_sweeps_certified`：object 的每段运动是否均通过障碍硬约束。
- `minimum_wall_clearance_mm`：执行时刻及高密度扫掠采样的最小墙间距。
- `max_overlap_mm3`、`overlap_exposure_mm3_s`：两夹爪合计的峰值相交体积及体积随时间的积分。
- `initial_overlap_mm3`：区分随机生成时已经发生的软相交。
- `path_length_mm`、`angular_path_deg`：平移与旋转路径长度。
- `max_*_acceleration_*`：实际控制变化对应的加速度。
- `rms_*_jerk_*`、`max_*_jerk_*`：按实际控制量计算的离散加加速度，含起步和结束时静止边界。
- `direct_baseline`：相同初末位姿的直线平移、最短姿态插值对照，不做避障优化；该对照不限制加速度，主要用于几何相交对比。

MPPI 是有限时域随机优化，无法保证任意初态都收敛或全局最短。软障碍有限惩罚也允许出现少量侵入。报告保留失败、侵入和运行时间，以便评估权重与采样分辨率的取舍。

重新计算一组实验时，将该组的 `base_scene_config.json` 传给 `--config`，将 `planner_config.json` 传给 `--planner-config`。平滑升级前的四项配置使用 `control_change`，新版使用 `control_jerk`。`scene_config.json` 记录回放所用的随机初态。

## 检查与来源

```powershell
.\Insertion_Sim\.venv\Scripts\python.exe -m unittest discover -s mppi_test -v
.\Insertion_Sim\.venv\Scripts\python.exe mppi_test\verify_experiment.py mppi_test\outputs\mppi_block36_batch10
```

测试包括已知相交体积、完整包容、圆弧与旋转相交、运动学一致性、六维随机性与种子复现、限速限加速度，以及连续墙检查。

`verify_experiment.py` 用 MuJoCo 四元数运算与几何变换独立核对保存轨迹的运动学、全体积墙约束、控制限幅和终点误差，输出 `verification.json`。

四项打分按相同的种子 0～9、每轮 64 条候选和一轮更新复测，10 组均到达目标，全部执行段通过两项硬约束。平移路径长度的中位数从 104.2 mm 降到 86.0 mm，十组夹爪相交体积的时间积分之和增加约 8.2%。见[对比汇总](outputs/mppi_simplified_final_batch10/summary.json)。

在同一批种子和采样设置下，使用加加速度项后，10 组均到达并减速到结束阈值内。各回合 RMS 加加速度的中位数，平移从 1.40 降到 0.64 m/s³，旋转从 47.98 降到 16.40 rad/s³。步数中位数从 52 增至 58.5，夹爪相交体积的累计时间积分增加约 18%。见[平滑对比](outputs/mppi_smooth_batch10/summary.json)。

36 步一段使用默认的 192 条候选和两轮更新。种子 0～9 全部到达，8 组执行 72 步、2 组执行 108 步，总计规划 22 次。保存轨迹的规划节奏和两项碰撞硬约束全部通过复核。见[分段执行汇总](outputs/mppi_block36_batch10/summary.json)。

算法参考：[Williams 等，Information Theoretic Model Predictive Control](https://arxiv.org/abs/1707.02342)、[Model Predictive Path Integral Control: From Theory to Parallel Computation](https://doi.org/10.2514/1.G001921)。
