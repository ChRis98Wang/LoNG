# QYRO T1-V2 仿真模型

来源为 [ChRis98Wang/forget-me-not 中的模型与溯源记录](https://github.com/ChRis98Wang/forget-me-not/tree/main/forget_me_not/t1/assets)。本项目的 t1.xml 为相同字节，SHA-256 为 `24dfd2f4b58d5e996e9332dcc5775d3de44b0d629bf0ab8f82481921da5aed39`。原始几何及惯量来自 [PrimebotTech T1-V2](https://github.com/PrimebotTech/primebot-t1-urdf/tree/3a3a8b1bb31233f9add4362ccb9389821e85d86c)，其 package.xml 标注 BSD，未注明具体版本。模型保留上游信息，使用简化碰撞几何，无需 STL。

12 路腿位置执行器按 FL、FR、RL、RR 排列，每腿 HIP_ROLL、HIP_PITCH、KNEE。前足球半径 22 mm，后轮半径 70 mm。后轮未接位置或速度指令，XML 设轴阻尼 0.5 N·m·s/rad。独立 MuJoCo 仿真加载时使用 1 ms 步长覆盖原文件的 2 ms，并按 TOML 配置腿部增益。限幅读取模型。所有几何和相机参数均需实机复核。

[Isaac Lab 资产](t1.usda) 由 [build_usd.py](../../scripts/build_usd.py) 从同目录 MJCF 生成。单个头部光学坐标系位于 `/T1/BASELINK/tof_main`。Isaac Lab 的 RayCasterCamera 直接复用该 ROS 光学坐标系，安装偏移只施加一次。修改配置中 xyz 或 pitch_deg 后要重新生成 USD。启动时会核对安装位姿。离线重建命令在脚本开头，建议使用单独的 Python 环境以免与 Isaac Lab 的 USD 依赖冲突。当前 Isaac Lab 配置的仿真频率为 400 Hz。
