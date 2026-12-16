# QYRO T1 训练与可行性评估

本版的训练入口是 `python -m long_t1.isaac.train`，使用 Isaac Lab 3.0、Newton + MJWarp、头部单路 `tof_main` 和双时间尺度 PPO。原论文用 G1 与 Isaac Lab / PhysX。当前目标是验证 T1 能否通过相同的分时间尺度学习方法，在无速度指令时自己起步、选路和停稳。

## 服务器第一次运行

在已激活的 Isaac Lab **3.0** Python 3.12 环境中，从仓库根目录执行。若服务器已经安装 Isaac Lab 3.0，直接沿用该环境的 Torch、Newton、Warp 和 MuJoCo。在开发机先配置这个私有仓库的读取权限。

```bash
git clone https://github.com/ChRis98Wang/LoNG.git
cd LoNG
python -c 'import torch, isaaclab, newton, warp, mujoco; print(torch.__version__, torch.cuda.is_available(), newton.__version__, warp.__version__, mujoco.__version__)'
CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.train \
  --device cuda:0 --num-envs 32 --steps 64 --iterations 2 \
  --minibatches 4 --epochs 2 --scene flat --out runs/lab_check
```

未安装 Isaac Lab 的机器可按 [3.0 官方安装指南](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) 先建立环境。项目提供 `python -m pip install -e '.[lab,test]'` 依赖声明。先确认服务器可用的驱动、CUDA 和 PyTorch 构建。不要在这个环境额外安装 `usd-core` 或沿用旧工程独立安装的 MuJoCo 4.1。Newton 1.6.1 对应 MuJoCo 3.12 与 MuJoCo Warp 3.12。运行不下载机器人、地面或贴图。首次执行需编译 Warp 内核。

## 正式训练与相位对照

建议先在同一张卡上跑基线。128 环境与 8 个 minibatch 是起测值，尚无服务器吞吐量实测。每轮 8,192 条 transition。观察显存、`samples_per_s`、`collect_s`、`update_s`、`approx_kl`、`kl_stop`、`positive_nav_fraction` 和完整回合结果。吞吐量按环境控制步计，不含初始化时间。首次看到的轮数不能用来推断最终收敛。

```bash
CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.train \
  --device cuda:0 --scene curriculum --num-envs 128 --steps 64 \
  --hidden 512 --epochs 5 --minibatches 8 --iterations 1000 \
  --frequency-hz 1.65 --duty 0.60 --hind-shift 0 --out runs/lab_base

CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.train \
  --device cuda:0 --resume runs/lab_base/latest.pt \
  --iterations 1000 --out runs/lab_base
```

续训在原轮数上追加，恢复模型、Adam、课程窗口及配置，重新开始物理回合、相机队列与循环记忆。每次正常结束和每隔 `--save-every` 轮保存 `latest.pt`。换卡使用可见设备重映射。旧版独立 MuJoCo 训练存档不直接续入此入口。使用本次 CPU 检查点续训时显式覆盖环境数、device、epochs 和 minibatches。它只用于验证代码，正式对照建议从头起训。

如果很长时间只站立，另开实验测试 `--scene flat --warmup`。平地混入约 10% 保持、10% 原地转向、40% 近程和 40% 一般行走。这组任务不能计入正常升级指标。用 `--resume ... --scene curriculum --no-warmup` 切回常规训练。保留零偏置对照，再独立重训 `--hind-shift -0.03`，使用同批布局、相同种子和总采样数。切勿用保持任务的高分代替行走评估。

## 评估与判读

```bash
CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.evaluate \
  --checkpoint runs/lab_base/latest.pt --device cuda:0 --episodes 32 \
  --scene flat --seed 3029 --output runs/lab_base/eval_flat.json
```

每环境只计首个回合，关闭预热，动作取均值，保留传感器噪声和丢帧。用不同 `--seed` 与 `--layout-seed` 做留出组。评估场景可换成 `post`、`l_wall`、`u_wall`、`stairs` 和 `mixed`。同一批并行环境共享各级的几何布局，各自采样目标和测量噪声。每个布局种子对应固定几何，跨种子复测能识别记路线的策略。

- 先看 `capture_rate`，要求距离 ≤0.50 m、航向误差 ≤0.10 rad。同时满足速度 <0.15 m/s、偏航速度绝对值 <0.30 rad/s 且持续两秒才计 `success_rate`。后者比论文的位姿捕获更严格。
- 平地、立柱、L 墙、U 墙、台阶、混合依次升级。每 64 个本级回合结算，成功率 ≥65% 升级，<20% 降级。课程仅在重置时切换，车道间距 16 m，局部坐标超过 ±6 m 纵向或 ±4 m 横向判失败。台阶可以绕行，要证明能爬楼还应检查轨迹。
- 训练日志单列 `visible_fraction`（有效格占比）及 `new_frame_fraction`（策略帧中新视觉帧的比例）。默认 10 Hz / 50 Hz 考虑丢帧后，长时后者应接近 0.196。`positive_nav_fraction` 统计合成导航回报为正的样本占比，含动作惩罚。
- 终止与截断分开。姿态越界、身体触碰和出界终止，成功与超时用重置前的观测估值，所有回合边界都清除 GAE 递推与循环状态。单独记录 `failure_rate` 和 `timeout_rate`，看滑移时同时看位移。

## 物理、感知与学习边界

| 模块 | 已有实现与判断 | 下一步验证 |
| --- | --- | --- |
| T1-V2 | 独立 USDA，17 个刚体，12 路腿 PD 80/4，腿矩上限 32 N·m，两个被动后轮阻尼 0.5。默认 400 Hz 积分、200 Hz 目标插值、50 Hz 策略 | 当前为简化碰撞体，训练关闭自碰撞。对齐实机电机限幅、延迟、轮胎摩擦和质量。用 `--physics-hz 1000` 复核时间步灵敏度 |
| 主 ToF | 仅头部中央窗口，BASELINK 向前 0.286 m、竖直 −0.014 m、下俯 7.5°。[外参依据](https://github.com/ChRis98Wang/forget-me-not/blob/main/forget_me_not/t1/depth.py)。光轴深度默认 72×42，视场暂取 87°×58°，延迟 20 ms，整帧丢失 2%，噪声标准差 8 mm | 用标定板或已知平面校内外参、时间偏移和深度定义。射线只与地面和场景盒体相交，未建模机体遮挡、多径与反光。没有额外相机或相机转动自由度 |
| 近足与记忆 | 单帧投影至 40×30 高度和有效掩码，5 cm 格距。站立无噪时最近可见地面约在原点前 0.82 m，足端下方当帧不可见 | 以 0.2 m/s 直行估算，最后一次直接观测到前足与后轮通过约隔 3.2 s、5 s。64 步 BPTT 为 1.28 s。先测掩蔽、延迟和转身回看，必要时引入带置信度的短期局部地图 |
| 位姿 | 运动补偿和相对目标使用仿真位姿，本体叠加噪声。Actor 只拿本体、目标、相位、主 ToF 格和帧时序 | 实机需要速度与里程计估计，比较不同里程计漂移下的成功率。不能从本项目推出单相机可独立定位 |
| 训练 | SRU Actor、LSTM 稳定 Critic、SRU 导航 Critic、地形重建与镜像约束共用一次 PPO 优化。稳定与导航的 γ 分别为 0.95 和 0.997，λ 为 0.95 和 0.97 | GAE 有效长度约 10/30 步。长时信用靠估值自举。平地 8 秒预算，未到附近时位置奖励仅最后 2 秒激活。应先检查有效到达样本，再比较双折扣与共享折扣 |
| 四足相位 | 基线为 1.65 Hz、60% 支撑、对角小跑。零偏置优先。新配置将占空比编码进原有八维相位特征 | [动作限幅复测](results/phase_clipped.csv) 改变了后腿偏置排名。还需独立训练的步态对照，不能用相位目标误差代替导航成功率 |
| 并行与迁移 | 已实测 Isaac Lab 3.0 的 Newton + MJWarp CPU 路径。采集、射线、相位和特权网格使用同设备的批张量。支持显式选择 `--physics isaacsim_physx`，需要安装兼容的 Isaac Sim | GPU、PhysX、真实机器人均未运行。论文使用 2,048 环境和 20,000 轮，当前验证规模远小于论文。先在目标机器检查显存及每步耗时，再扩大规模 |

详见 [LoNG 方法与附录](https://arxiv.org/html/2612.15247v1)、[Isaac Lab 后端说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/backends_and_presets.html) 和 [3.0 迁移说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/migrating.html)。更早的 [网络与奖励笔记](LoNG_T1.md) 记录了独立 MuJoCo 基线和参考步态实验。

## 本次 CPU 训练和独立复测

实际使用 Python 3.12、Isaac Lab 3.0.0、Newton 1.6.1、Warp 1.17.0、MuJoCo 及 MuJoCo Warp 3.12.0。测试机器沿用 PyTorch 2.8.0 CPU，只安装本次无图形训练需要的模块。官方 3.0.0 wheel 声明的 PyTorch 是 2.11.0，GPU 环境应以官方安装为准。CPU 测得每轮吞吐量中位数 38.6 控制步/秒，不能用于估计 GPU 性能。

```bash
python -m long_t1.isaac.train --device cpu --scene curriculum --num-envs 4 \
  --steps 64 --iterations 8 --epochs 2 --minibatches 2 --save-every 2 --out runs/lab512
python -m long_t1.isaac.evaluate --device cpu --checkpoint runs/lab512/latest.pt \
  --scene flat --episodes 4 --seed 3029 --output runs/lab512/eval.json
python -m long_t1.isaac.train --device cpu --resume runs/lab512/latest.pt \
  --iterations 8 --out runs/lab512
python -m long_t1.isaac.evaluate --device cpu --checkpoint runs/lab512/latest.pt \
  --scene flat --episodes 4 --seed 3029 --output runs/lab512/eval16.json
```

网络 10,664,311 参数，隐藏层宽度 512。共 [16 轮采样和更新](results/isaac_updates.jsonl)，4,096 个控制步，64 次 Adam 更新。[8 个完整训练回合](results/isaac_episodes.jsonl) 都在平地超时。续训 8 轮实测新帧比例 19.58%。检查点保留了训练状态。评估采用相同的四个留出目标，便于逐项对照。

| 确定性评估 | 初始平均距离 | 结束平均距离 | 严格成功 | 物理失败 | 超时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [第 8 轮](results/isaac_eval08.json) | 1.430 m | 1.467 m | 0/4 | 0/4 | 4/4 |
| [第 16 轮](results/isaac_eval16.json) | 1.430 m | 1.466 m | 0/4 | 0/4 | 4/4 |

初始短训未表现出向目标移动的能力。第一阶段应检查目标距离变化、触地与抬脚、姿态和停稳。此处没有证据支持绕行、上下楼或真机成功。验证命令为 `python -m pytest -q`，其中 [Isaac Lab 集成测试](../tests/test_isaac_backend.py) 需安装 Isaac Lab 才能执行。该测试检查四足接触、主相机帧、柱体的视觉与实际物理碰撞、局部重置及截断后循环回放。
