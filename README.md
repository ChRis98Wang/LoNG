# LoNG · QYRO Q1 V3 双足导航

## Q1 V3 · Isaac Lab 3.1

[离线技术报告 · 下载 HTML 后打开](Q1_LAB31.html) · [模型来源与 SHA-256](q1_core/SOURCES.md) · [配置工厂](q1_lab/config.py) · [策略与 PPO](q1_long/lab31.py)

本分支的 Q1 默认入口为 `python -m q1_lab`，直接使用 Isaac Lab v3.1.0 的 `ManagerBasedRLEnv`、Newton / MJWarp、Gymnasium 和批量 Torch。保留 LoNG 的 SRU 和双时域 PPO。软风险场从本体感知与深度历史估计，由局部表面起伏、障碍和落差监督。 全身 22 关节自由控制。相对指令给出速度或导航路线，落脚位置由双足策略选择。原单程任务为 `legacy`。混合地形为 `mixed`，连续通过门槛、家具和坡面后站稳。

### 安装和 CPU 核验

使用官方 [Isaac Lab v3.1.0](https://github.com/isaac-sim/IsaacLab/tree/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278) 的 Python 3.12 环境和 Newton 基础依赖。全新环境可在该版本的 IsaacLab 根目录执行 `uv sync --frozen`。已具备环境时直接激活。在本仓根目录运行以下命令，每次只加载一个仓库。厂商原始 XML 或已核验的无网格 XML 由用户按[来源说明](q1_core/SOURCES.md)放在外部。USD 在本机生成，缓存与训练输出请放在 Git 之外。

```bash
source /path/to/IsaacLab-3.1.0/.venv/bin/activate
export Q1_MODEL="$HOME/.local/share/qyro-q1-v3/q1_v3.xml"
python -m q1_lab list
CUDA_VISIBLE_DEVICES="" python -m q1_lab.verify --report /tmp/q1-long-verify.jsonl
CUDA_VISIBLE_DEVICES="" python -m q1_lab smoke --device cpu --task mixed --num-envs 2 --steps 6 --level 1 --dr
CUDA_VISIBLE_DEVICES="" python -m unittest q1_lab.test_robot q1_lab.test_transitions q1_lab.test_odometry q1_lab.test_shadow q1_long.tests.test_lab31
```

`verify` 默认用 48×32 两路 CPU 检查全部 17 个实际场景，含物理运动、接触子步、传感帧龄、部分重置和终止帧。训练和 smoke 默认深度为 288×190。官方环境已用 `python -m q1_lab.verify --width 288 --height 190` 逐项复测。CPU 已完成短更新、续训、评估及无窗口回放。当前没有 GPU 吞吐、收敛或真机性能数据。

### 选择任务与训练

下表任一任务名都可替换 `task`。以下单卡示例用于驱动及依赖满足 3.1 要求的独立训练机。按显存逐步调整并行数，当前提供单进程单设备训练。使用 `--device cpu` 可做小规模验证。训练默认启用 DR，`--level curriculum` 自动调级，整数固定难度。训练与评估使用不同场景种子空间，eval 与 play 共用留出集。

```bash
task=mixed
out="$HOME/q1-runs/long-$task"
python -m q1_lab train --device cuda:0 --task "$task" --num-envs 8 --level curriculum --variants 2 --seed 19 --steps 32 --iterations 100 --out "$out"
python -m q1_lab train --device cuda:0 --resume "$out" --out "$out" --iterations 100
python -m q1_lab eval --device cpu --checkpoint "$out" --task "$task" --level 1 --seed 12033 --num-envs 2 --steps 3000 --trace "$out/evaluation.jsonl"
python -m q1_lab play --device cpu --checkpoint "$out" --task "$task" --level 1 --seed 12034 --steps 600 --headless
python -m q1_lab.shadow --device cpu --checkpoint "$out" --input /path/to/sensors.npz --out "$out/predictions.jsonl"
```

`play` 可用 `--render` 打开 Newton 可视化，本轮只测了 headless。训练输出 `latest.pt` 与 `metrics.jsonl`。同任务、种子、档位、布局数、DR、回合长度与并行数恢复课程窗口。恢复会启动新回合。新格式为 `q1-isaaclab-3.1-v1`，传感合同为 `q1-sensors-v1`。旧 MuJoCo 权重继续用下方原入口。评估可跨同族任务，须按目标任务选择控制映射。shadow 严格读取十个机载字段及可选 reset，输出动作和关节目标日志，禁止覆盖已有日志，无硬件写入。

| 任务名 | 场景 / 目标 | 级别 | Gym ID |
|---|---|---|---|
| `legacy` | 原有四级单程导航 | 0–3 | `Isaac-Q1-LoNG-legacy-v0` |
| `flat` | 平地行走与站稳 | 0–3 | `Isaac-Q1-LoNG-flat-v0` |
| `velocity` | 全向速度与转向跟踪 | 0–3 | `Isaac-Q1-LoNG-velocity-v0` |
| `ramp` | 纵向斜坡 | 0–3 | `Isaac-Q1-LoNG-ramp-v0` |
| `cross_slope` | 横坡通行 | 0–3 | `Isaac-Q1-LoNG-cross-slope-v0` |
| `threshold` | 跨门槛 | 0–3 | `Isaac-Q1-LoNG-threshold-v0` |
| `low_steps` | 低台阶 | 0–3 | `Isaac-Q1-LoNG-low-steps-v0` |
| `stairs_up` | 上楼站稳 | 0–3 | `Isaac-Q1-LoNG-stairs-up-v0` |
| `stairs_down` | 下楼站稳 | 0–3 | `Isaac-Q1-LoNG-stairs-down-v0` |
| `corridor` | 窄走廊通行 | 0–3 | `Isaac-Q1-LoNG-corridor-v0` |
| `furniture` | 绕过家具与箱子 | 0–3 | `Isaac-Q1-LoNG-furniture-v0` |
| `clutter` | 密集小障碍 | 0–3 | `Isaac-Q1-LoNG-clutter-v0` |
| `rough` | 连续起伏地面 | 0–3 | `Isaac-Q1-LoNG-rough-v0` |
| `rubble` | 碎石路 | 0–3 | `Isaac-Q1-LoNG-rubble-v0` |
| `stones` | 随机踏石通行 | 0–3 | `Isaac-Q1-LoNG-stones-v0` |
| `gaps` | 跨沟缝 | 0–3 | `Isaac-Q1-LoNG-gaps-v0` |
| `mixed` | 混合地形 | 0–3 | `Isaac-Q1-LoNG-mixed-v0` |

### Gym 与传感器

先导入 `q1_lab` 完成注册。官方 `isaaclab_tasks.utils.parse_env_cfg` 能解析这些 ID。自定义任务种子、场景和相机请在创建配置时传入，确保碰撞几何和标签一致。策略训练使用本仓 CLI 和原有 PPO 网络。示例读取配置并启动原生 Gym 环境。

```python
import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from q1_lab import IDS, make_cfg

task = "mixed"
cfg = make_cfg(task, device="cpu", num_envs=2, level=1, variants=1)
with launch_simulation(cfg, launcher_args={"device": "cpu", "device_explicit": True}):
    env = gym.make(IDS[task], cfg=cfg)
    try:
        obs, _ = env.reset()
        obs, reward, terminated, truncated, extras = env.step(torch.zeros(2, 22))
    finally:
        env.close()
```

控制 50 Hz，物理 500 Hz，ToF 10 Hz。Actor 只读 `obs["policy"]` 中的 IMU、q、dq、上次动作、相对指令、步态及带帧龄的光轴 Z 深度。默认安装位和内参是仿真假设。可传 `--camera camera.json` 设置 `width,height,fx,fy,cx,cy,offset,pitch,near,far`，角度单位 rad，长度单位 m。终止前观测见 `extras["final_obs"]`，训练专用标签及地形在 `obs["critic"]`。版本基线为 `57fce1b778b1428b6aaa1aa96486a0e401e14ad3`。

## Q1 · 原 MuJoCo 对照入口


[安装、训练、评估与只读回放](q1_long/Q1.md) · [外部模型与来源](q1_core/SOURCES.md) · [双足步态、传感接口和随机化](q1_core/README.md)

[离线技术报告 · 下载后打开 HTML](Q1_TASKS.html) · [场景参数](q1_core/SCENES.md)

`python -m q1_long.train --list-tasks` 列出 17 个 MuJoCo 任务。使用 `--task mixed` 训练混合地形，或单独选择坡道、楼梯、家具、碎石、沟缝等场景。双时间尺度 PPO 和 SRU 使用机载传感器构建局部风险特征。机器人自行决定迈步，通行、稳定和碰撞决定成绩。

CPU 已验证训练、评估、v2 续训和只读回放。v1 可用于评估和回放，加载时移除旧落脚点控制。仓库不附模型或已训练策略。

---

# LoNG · QYRO T1 四足自主导航

[双卡监控与每卡 20 GiB 校准](docs/Monitoring.md) · 在仓库根目录运行 `python scripts/monitor_long.py --root runs`，打开 [本机看板](http://127.0.0.1:16008)。支持历史对比、按回合加权、KL 诊断和一键复制摘要或表格。可直接读取已有日志。

## 本分支的训练入口 · LoNG-Toy-T1-v0

使用 Python 3.12、Isaac Lab 3.1、Newton 1.9 和 MJWarp 4.1。环境注册到官方 `ManagerBasedRLEnv`。下文旧版导航基线使用独立入口，不能替代本分支的训练命令。

```bash
python -m pip install -e '.[lab,test]'
python -m pytest -q
python -m long_t1.isaac.toy_train --device cpu --num-envs 8 --steps 8 --smoke --iterations 1 --out runs/check
python -m long_t1.isaac.toy_train --device cuda:0 --num-envs 128 --steps 64 --minibatches 4 --iterations 2000 --out runs/risk
python -m long_t1.isaac.toy_train --resume runs/risk/latest.pt --out runs/risk --iterations 500
python -m long_t1.isaac.evaluate --checkpoint runs/risk/latest.pt --scene toy_l0_4 --episodes 16 --layout-seed 9481 --device cuda:0
python -m scripts.benchmark_t1 --device cuda:0 --batch 16
```

### 落足风险场

12 级从 4 到 96 个玩具，布局、射线、重置和标签共用同一车道。单程目标 x=3.27 m，横向限于 ±0.40 m。到达要求 x≥3.12 m 且平面误差≤0.14 m。`reached` 仅记录曾到达。课程的两项门槛分别看保持终点位姿并站稳 2 秒的比例（`settled`），以及站稳且碰撞合格的比例（`success_rate`）。默认允许最多 2 次、峰值不超过 60 N，严格模式要求零碰撞。最后一个控制步的接触也参与结算，合格奖金只发一次。旧检查点续训沿用等级并清空旧统计窗口。固定场景的随机化强度由指定场景决定。

评估默认 `--dr-mode full`，视觉扰动按完整进度及当前等级的轻重比例采样。`checkpoint` 恢复保存的视觉进度，`clean` 关闭本任务的物理和视觉随机化。三个模式均使用传感器里程计。

新训练将接近惩罚从 4 cm 开始，间隙为零时满罚。前足按球体、后轮按半径 70 mm、宽 30 mm 的圆柱估计间隙，近似轮轴与车道横向平行。实际碰撞仍按 Newton 的接触力统计。旧检查点恢复保存的距离阈值，几何和结算规则使用当前代码。建议用新实验比较改动前后的结果。

风险标签使用相对场地地面的高度，避免趴低时把平地误标。27×20 预测区域从 40×30 的第 0–26 行、第 5–24 列裁出。用关节正运动学、重力和摆动剩余时间估计四足采样位置，外推最多 120 ms。风险概率和梯度经零初始化、有界残差修正 12 个关节动作，概率在残差路径上停止反传。新训练采用 `occupancy-v2`，以格心占用做 BCE 监督，前足直接采样，后轮按投影覆盖长度加权一次。无版本标识的旧权重继续使用旧软标签和池化。`--risk-weight 0` 同时关闭风险监督、动作残差和风险标签采集。这是短时近似，尚无落足精度保证。

物理和视觉扰动按等级采样。Newton 写入滑动摩擦、质量、惯量、质心、增益、力矩上限和关节参数。外推力按线冲量近似。配置中的滚动摩擦、接触阻尼比和外力矩未接入。配置仅支持单程和默认场地几何。大规模训练若受 12 车道的建模开销限制，可以指定 `--scene toy_l0_4` 仅生成一条车道做性能测试，固定场景不升降级。

### 如何判断能否上机

- 本分支新检查点使用 `t1-odo-z-v1`。旧检查点即使维度相同也不得直接续训。原导航基线仍保留仿真真值观测。
- `long_t1.shadow.Shadow.load(path, [x, y, yaw])` 用起始朝向坐标系的单个目标初始化。调用 `step(now, gyro, gravity, q, dq, wheel, depth_z=..., exposure=...)`。时间共用单调时钟，单位 s。关节按 FL、FR、RL、RR 排列，每腿 roll、pitch、knee，单位 rad 和 rad/s。后轮编码器为 RL、RR。陀螺仪为机体系 rad/s，重力为机体系单位向量。没有新图时省略两个深度参数。启动阶段仍需按 50 Hz 输入本体，首个重置后曝光的有效帧到达前返回 `None`，不得把它解释成零关节角。超时 300 ms 或运行中有效格不足时锁存故障。默认至少需要 12 个有效格，需用真机录包校准。
- 50 Hz 本体，10 Hz 头部主 ToF。输入为校正后的 190 行 × 288 列光轴 Z 米值，范围 0.25–6 m。默认安装在机身 (0.286, 0, −0.014) m，前向下俯 7.5°。真机要复核内外参、深度定义、输出延迟和时钟同步。仅使用起始目标、腿轮里程计、相位和历史动作。无接触力、全局位姿、真值速度或地形输入。干净观测和地形供价值网络、奖励和辅助训练使用。
- 回放入口只返回预测关节目标，无电机写入。时序异常、断流、无效图像和非有限输入会锁存错误，需要显式 reset。真机里程计打滑、时延和关节标定尚未验证。先核对实录与仿真输入，做留出布局闭环测试、急停和限幅测试，再考虑有保护的台架实验。
- 动作和反馈延迟用相邻采样线性插值。400 Hz 法向力历史扣除地面分量取各连杆峰值，按 50 Hz 控制步合并触碰。此方法假设车道里只有地面与玩具、机器人无自碰。它不提供逐玩具接触身份。
- 统一使用 5 cm 网格。相机每 5 步投影，帧间直接从曝光网格变换，移动时有栅格量化误差。地形查询按空间索引缩小候选集后精确检测。训练时固定随机布局种子，评估要更换 `--layout-seed`，避免把记住地图当成视觉泛化。
- 记录 `collect_samples_per_s`、`update_samples_per_s`、整轮 `samples_per_s`、CUDA 峰值显存、碰撞、零碰撞到达和里程计误差。首轮含编译成本。对比吞吐要固定 rollout 长度和优化步数，同时检查 KL 提前停止。显存不足先增加 minibatches 或减少环境数。CPU 验证覆盖了接触、超时重置和短训续训，不代表 GPU 性能或策略收敛。

## 旧版导航基线

给 T1 一个平面目标和终点朝向。固定 ToF 提供地形，50 Hz 循环策略输出 12 个腿部位置目标，两个后轮只施加阻尼。训练同时优化接触稳定和目标到达，四足相位可独立调节。

**Isaac Lab 3.1 任务** `LoNG-Navigation-T1-v0` 直接注册到官方 `isaaclab.envs:ManagerBasedRLEnv`，按四足速度跟踪样例拆分各项配置。训练与评估共用一个环境，保留 LoNG 双时间尺度 PPO。当前仅完成 CPU 短训和接口复测，尚无可部署策略。详见 [Isaac Lab 训练与技术可行性](docs/IsaacLab.md)。

[开发与复现说明](docs/LoNG_T1.md) · [四足相位调参](docs/phase.md) · [相机与训练配置](configs/t1.toml) · [仿真模型来源](long_t1/assets/README.md) · [LoNG 论文](https://arxiv.org/abs/2612.15247)

## 头部主 ToF

仅启用 `BASELINK/tof_main`，原生深度帧为 **288×190**（宽×高），10 Hz。在当前模型中，光心相对机身原点前移 286 mm、左右居中、下移 14 mm，向正前方下俯 7.5°。水平站立时，最近一排像素约在机身原点前 0.810 m 看到地面。前足正下方需要依赖历史信息。图示采用仿真参数，实机外参与视场仍需标定。

![主 ToF 的侧视、俯视与平地盲区](docs/figures/tof_main.svg)

[查看六个场景的原生深度帧](docs/figures/T1_tof_depth.png) · [相机定义](long_t1/isaac/camera.py) · [场景配置](long_t1/isaac/t1_env_cfg.py) · [Manager 任务项](long_t1/isaac/mdp)

## Isaac Lab 3.1 训练

在已有 Isaac Lab 3.1 的 Python 3.12 环境运行。默认使用 Newton + MJWarp，无需图形界面。已包含 [T1 USD](long_t1/assets/t1.usda) 及全部障碍物生成代码。

```bash
git clone https://github.com/ChRis98Wang/LoNG.git
cd LoNG
CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.train \
  --device cuda:0 --scene curriculum --num-envs 128 --steps 64 \
  --hidden 512 --minibatches 8 --iterations 1000 --out runs/lab_base
```

建议先以 8 到 32 个环境测显存，再增大批次。旧默认分辨率的检查点在恢复时会提示并升级为 288×190。评估、续训、CPU 复跑、预热和相位对照见 [IsaacLab.md](docs/IsaacLab.md)。各进程请分开输出目录。下方保留早期独立 MuJoCo 的复核指令。

## 1. 独立 MuJoCo 基线安装和预检

Linux，建议 Python 3.12。私有仓库需先在开发机上配置有读取权限的 GitHub 账户。仓库已包含独立的简化 T1-V2 MJCF，无需原始 STL、ROS 或外部数据集。

```bash
git clone https://github.com/ChRis98Wang/LoNG.git
cd LoNG
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
python -m pytest -q
python -m long_t1.calibrate --hind-shift -0.03 0 0.02
```

NVIDIA 服务器将安装 CPU 版 PyTorch 的命令换为下行。先用 4 个环境检查，按吞吐量和内存再增加环境数。当前使用 CPU MuJoCo 仿真和射线检测，CUDA 用于网络计算。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

## 2. 独立 MuJoCo 训练与续训

以下第一条命令使用小网络检查完整流程。后面的对照组使用默认宽度 512。所有命令从仓库根目录运行。

```bash
python -m long_t1.train --hidden 64 --num-envs 4 --steps 64 \
  --iterations 2 --epochs 2 --minibatches 2 --out runs/smoke

CUDA_VISIBLE_DEVICES=0 python -m long_t1.train --device cuda \
  --num-envs 16 --steps 64 --iterations 100 --workers 4 --out runs/base

CUDA_VISIBLE_DEVICES=0 python -m long_t1.train --device cuda \
  --num-envs 16 --steps 64 --iterations 100 --workers 4 \
  --hind-shift -0.03 --out runs/hind_late

python -m long_t1.train --resume runs/base/latest.pt --out runs/base --iterations 100
```

这里的 100 轮用于采样和比较，不能据此假定收敛。两组实验要按相同样本数比较。续训时继承配置、参数、优化器和课程状态，重新初始化物理回合与循环记忆。修改网络宽度应开新实验。

- `runs/*/metrics.jsonl` 记录两路奖励、KL、裁剪比例、可见网格比例、采样与更新耗时。
- `runs/*/episodes.jsonl` 记录完成回合的到达、跌倒或碰撞、超时、接触误差和滑移。没有回合结束时不会写入新行。
- `latest.pt` 每 10 轮和正常结束时原子替换。每个实验用独立目录。
- 选用固定场景时加 `--scene flat`、`post`、`l_wall`、`u_wall`、`stairs` 或 `mixed`。默认按成功率升降级。

## 3. 独立 MuJoCo 评估与调相

```bash
python -m long_t1.evaluate --checkpoint runs/smoke/latest.pt \
  --scene flat --episodes 2 --seed 2029 --output runs/smoke/eval.json

cp runs/base/latest.pt runs/base/frozen.pt
python -m long_t1.sweep --checkpoint runs/base/frozen.pt \
  --frequency-hz 1.55 1.65 1.75 --duty 0.56 0.60 0.64 \
  --hind-shift -0.03 -0.02 0 0.02 --scene flat --episodes 8 \
  --seed 2029 --holdout-seed 3029 --csv runs/base/phase.csv
```

只在已经会行走的策略上解释扫描结果。所有候选都低于 50% 停稳成功率时，扫描器不推荐参数。平地过关后再用 U 形墙和台阶复测。可用 `--initial-phase 0.55` 交换首先进入摆动的对角组。

## 4. 早期独立 MuJoCo 测试

本地 Python 3.12、MuJoCo 4.1.0、PyTorch 2.8.0 CPU 完成 57 项测试及 512 维网络两轮更新。[参考步态复测](docs/results/phase_recheck.csv) 用 4 个独立起相，各走 8 秒。后腿相位 −0.03 周期可减少支撑误差，伴随横向漂移增加。[加入策略限幅后](docs/results/phase_clipped.csv) 排名反转，当前默认后腿零偏置。[短训策略](docs/results/early_policy.csv) 尚无法到达终点。详见 [开发记录与差异](docs/LoNG_T1.md)。

本项目参考 [Fan Yang 等人的 LoNG](https://long-humanoid.github.io/)，独立实现针对四足 T1 的实验版本。仿真状态估计、ToF 外参、执行器响应和接触几何仍需硬件标定。
