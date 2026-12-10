# 资产来源

本包供课题组复现实验用。场景源自 RoboRSI1021 的工程插装环境。自由插头、带孔壁的插座和双列标记板来自项目的工程建模，生成逻辑可在原工程的 `src/roborsi1021/engineering_grasp_scene.py` 中追溯。

机械臂和夹爪的网格分别对应 Universal Robots UR5e 和 Robotiq Hand-E。网格从原工程的 `assets/assembly/meshes/` 选取，源文件来自 `mujoco_ur5e_hande/assets/meshes/`。原工程的 `provenance/import-manifest.json` 记录了导入时的文件名和 SHA-256，机械臂和夹爪 OBJ 首行保留了导出时的 USD 节点名。

原工程的 `THIRD_PARTY_NOTICES.md` 分别记录了工程代码和第三方网格的来源。随网格交付的文件中未找到公开再分发许可。对外发布或提供下载前，请向相应权利方核实授权范围。MuJoCo 运行时由接收方单独安装，按其发行包所附许可使用。
