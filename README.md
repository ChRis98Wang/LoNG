# LoNG · T1 四足精准落足

## LoNG-Precision-T1-v0

在 Isaac Lab 3.1 Manager 环境训练。独立入口使用 [t1_precision.toml](configs/t1_precision.toml)，直接从零开始，无需先训练玩具任务或加载其他策略。

```bash
python -m pip install -e '.[lab,test]'
python -m long_t1.isaac.precision_train --device cpu --num-envs 8 --steps 10 --iterations 2 --smoke --out runs/check
python -m long_t1.isaac.precision_train --device cuda:0 --num-envs 128 --minibatches 4 --steps 64 --iterations 2000 --out runs/precision
python -m long_t1.isaac.precision_train --resume runs/precision/latest.pt --iterations 500 --out runs/precision
python -m long_t1.isaac.evaluate --checkpoint runs/precision/latest.pt --scene stones_5 --layout-seed 9481 --episodes 16 --device cuda:0
```

| 场景 | 每侧踏面数 | 边长 | 高度 | 每只脚至少命中 |
|---|---:|---:|---:|---:|
| stones_0 | 2 | 19 cm | 2.5 cm | 1 |
| stones_1 | 4 | 18 cm | 3 cm | 2 |
| stones_2 | 6 | 16 cm | 3.5 cm | 5 |
| stones_3 | 8 | 14 cm | 4 cm | 6 |
| stones_4 | 8 | 12 cm | 4.5 cm | 7 |
| stones_5 | 8 | 10 cm | 5 cm | 8 |

默认 `--scene stones` 按 64 回合窗口自动升降级，成功率 ≥65% 升级，<20% 降级。标称首排 x=0.98 m，间距 22 cm，中心 y=±15 cm。第 2 至 5 级加入纵向变化，间距范围 19–25 cm。第 4 和 5 级双轨一起转弯，横向偏移最多 6 cm。末排 x 不变，终点在末排后 65 cm。旧权重回放也会使用新布局与计分。同侧前足与后轮各有独立的下一排目标。策略只收到终点和终点朝向，无外部逐足落点序列。测试时换布局种子并与遮挡深度的结果比较，检查是否记住固定间距。

### 落点监督与奖励

1. 用单头深度栅格和本体更新 LoNG 循环状态。辅助头预测四个足端到下一踏面中心的相对 xy。每腿只监督 1.25 m 内的目标，真值只在训练端计算。预测量停止梯度后经过零初始化的小幅残差修正 12 维动作。PPO 继续更新动作头及循环特征，辅助头由 Smooth L1 监督。
2. 足端连续两个控制步卸载到 2 N 以下、再次加载超过 5 N 时检查落地。要求非地面竖向力超过 5 N，足心投影距边缘至少 8 mm，扣除半径的高度误差小于 12 mm。卸载后经过 2–5 N 区间仍会等待首次加载。每脚每排只计一次，以相邻排实际中点划分归属，漏排单独记录为 `skipped_rows`。落点误差按落地所在排计算，`planned_error_mm` 另计对原目标的误差。后轮按轮心投影近似，鞋底实际接触斑和滚动期间的轨迹没有精确重建。
3. 接触奖励区分中心偏差、相位和踏面间落地。各腿达到命中数门槛，且至少一半门槛次数的落地在触地相位 ±0.16 周期以内，最后一级还要求踏面区无脚踩底板。到达终点并稳定 2 秒才记成功。场景保留底板，实际空隙跌落风险须另测。
4. 同时读 `stone_coverage`、`phase_coverage`、`floor_contact_s` 和每腿覆盖率。落点误差按发生的落地尝试加权，没有尝试时为 null。检查 `landing_valid_fraction` 与 `landing_loss`，不得用辅助损失替代命中率。

### 如何判断能否上机

- 本分支新检查点使用 `t1-odo-z-v1`。旧检查点即使维度相同也不得直接续训。原导航基线仍保留仿真真值观测。
- `long_t1.shadow.Shadow.load(path, [x, y, yaw])` 用起始朝向坐标系的单个目标初始化。调用 `step(now, gyro, gravity, q, dq, wheel, depth_z=..., exposure=...)`。时间共用单调时钟，单位 s。关节按 FL、FR、RL、RR 排列，每腿 roll、pitch、knee，单位 rad 和 rad/s。后轮编码器为 RL、RR。陀螺仪为机体系 rad/s，重力为机体系单位向量。没有新图时省略两个深度参数。启动阶段仍需按 50 Hz 输入本体，首个重置后曝光的有效帧到达前返回 `None`，不得把它解释成零关节角。超时 300 ms 或运行中有效格不足时锁存故障。默认至少需要 12 个有效格，需用真机录包校准。
- 50 Hz 本体，10 Hz 头部主 ToF。输入为校正后的 190 行 × 288 列光轴 Z 米值，范围 0.25–6 m。默认安装在机身 (0.286, 0, −0.014) m，前向下俯 7.5°。真机要复核内外参、深度定义、输出延迟和时钟同步。仅使用起始目标、腿轮里程计、相位和历史动作。无接触力、全局位姿、真值速度或地形输入。干净观测和地形供价值网络、奖励和辅助训练使用。
- 回放入口只返回预测关节目标，无电机写入。时序异常、断流、无效图像和非有限输入会锁存错误，需要显式 reset。真机里程计打滑、时延和关节标定尚未验证。先核对实录与仿真输入，做留出布局闭环测试、急停和限幅测试，再考虑有保护的台架实验。
- 动作和反馈延迟用相邻采样线性插值。400 Hz 法向力历史扣除地面分量取各连杆峰值，按 50 Hz 控制步合并触碰。踏石使用当前控制步的非地面竖向分量判定命中。
- 统一使用 5 cm 网格。相机每 5 步投影，帧间直接从曝光网格变换，移动时有栅格量化误差。地形查询按空间索引缩小候选集后精确检测。训练时固定随机布局种子，评估要更换 `--layout-seed`，避免把记住地图当成视觉泛化。
- 记录 `collect_samples_per_s`、`update_samples_per_s`、整轮 `samples_per_s`、CUDA 峰值显存、各腿命中情况和里程计误差。首轮含编译成本。对比吞吐要固定 rollout 长度和优化步数，同时检查 KL 提前停止。显存不足先增加 minibatches 或减少环境数。CPU 验证覆盖了接触、超时重置和短训续训，不代表 GPU 性能或策略收敛。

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
