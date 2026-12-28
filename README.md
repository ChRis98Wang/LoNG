# LoNG · T1 Precision

**先用一张卡训练到 `memory`，再从同一份达标权重启动六组 `field`。** 六组采用相同的选点规则和整腿碰撞事件模型，各自训练，只比较哪些信息直接送进关节动作头。实验的判断标准是机器人能否在随机玩具布局中无碰撞地停稳，同时把后脚准确落在指令点上。

[实验设计和历史记录](docs/ExperimentLog.md#precision-head) · [训练入口](long_t1/isaac/precision_train.py) · [课程门槛](long_t1/isaac/precision_course.py) · [停车控制](long_t1/isaac/precision_control.py) · [触地配对](long_t1/isaac/placement_tracking.py)

## 训练公共模型

使用已安装 Isaac Lab 3.1、Newton 1.9、MJWarp 4.1 和 PyTorch 的 Python 3.12 环境。两台服务器使用同一份代码。在新目录检出分支，保留已有训练目录和存档。

```bash
git clone --single-branch --branch feat/precision-first-v20 \
  https://github.com/ChRis98Wang/LoNG.git LoNG-precision
cd LoNG-precision
```

下面两种启动方式选一种。示例使用 4004 的物理 GPU 2。通过 `CUDA_VISIBLE_DEVICES` 只暴露一张卡后，进程内设备为 `cuda:0`。

**从零训练**，依次完成停车、指定落足和空间记忆。

```bash
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/head/common --stage park --through memory \
  --device cuda:0 --iterations 50000
```

**已有 [c1017de](https://github.com/ChRis98Wang/LoNG/commit/c1017de) 的正式 Park 达标存档**，可从 Place 开始。将 `PARK_PT` 指向实际路径。旧版从 Place 起使用了不同的落足执行方式，旧 Place、Memory 和 Field 权重均不能作为新实验的起点。

```bash
PARK_PT=/path/to/old/park/passed.pt
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/head/common --stage place --source "$PARK_PT" \
  --through memory --device cuda:0 --iterations 50000
```

每阶段的 50,000 轮是上限。前三阶段达标后写入本阶段的 `passed.pt`，启动下一阶段时重建模拟器、优化器、运行状态和验收窗口。若未达标，先查 `metrics.jsonl` 和 `episodes.jsonl`。`latest.pt` 可用于诊断，不能替代正式达标权重。每个输出阶段使用空目录。

## 从同一份 Memory 启动六组 Field

确认 `runs/head/common/memory/passed.pt` 已生成。两台机器都要能读取**同一份新 Memory 存档**。若本地路径不同，先在对应机器上设置 `export MEMORY_PT=/实际路径/common/memory/passed.pt`。

在两台服务器的仓库根目录分别运行[启动器](scripts/train_head.py)。去掉 `--launch` 只预览。正式启动先在 CPU 验证每个变体的权重迁移，并检查指定 GPU 是否已有计算进程和输出路径是否已存在，不会停止旧任务。核对两台机器打印的 Memory SHA256。若使用非共享存储，请先把权重同步到相应路径，再比对两份文件的 `sha256sum`。

**4004** 使用 GPU 2 和 0。

```bash
python -m scripts.train_head --host 4004 --source "${MEMORY_PT:-$PWD/runs/head/common/memory/passed.pt}" --launch
```

**2101** 使用 GPU 1、3、4、5。

```bash
python -m scripts.train_head --host 2101 --source "${MEMORY_PT:-$PWD/runs/head/common/memory/passed.pt}" --launch
```

启动器会返回各进程 PID。请核对 `runs/head/<组名>/console.log` 和 `runs/head/<组名>/field/metrics.jsonl` 的首轮更新。在某台机器只跑部分组时，给命令追加 `--only` 和该机要跑的组名，例如在 4004 加 `--only full`。公共阶段只使用 `target` 条件。Field 省略 `--variant` 时默认用 `full`。Field 首次达标保存 `passed.pt` 后继续到训练上限。

默认空场 608 个并行环境，玩具阶段 544 个环境。每轮 64 步，PPO 3 遍、每遍 4 批，初始学习率 2e-5。20 GiB 是显存规划目标，实际占用需在训练机测量。若需减小显存占用，可统一加 `--num-envs 512`，保持六路采样量可比。

## 六组究竟比较什么

所有组都使用同一套传感器、相位时钟、里程计、历史地形查询、几何筛选和经验事件排序。下表的「风险」「地图」「预警」指**额外直接送入动作头的信息**。即便是 `target`，其锁定落点也已经过 Field 的风险筛选。表中为动作头第一层的实际输入维数。

| 机器 / GPU | `--variant` | 风险 8 维 | 地图 40 维 | 预警 4 维 | 输入维数 | 对照问题 |
|---|---|---|---|---|---:|---|
| 4004 / 2 | `target` | — | — | — | 532 | 只知道执行目标，能否完成动作 |
| 2101 / 1 | `risk` | 有 | — | — | 540 | 知道该落点的风险后，是否会改变摆腿 |
| 2101 / 3 | `map` | — | 有 | — | 572 | 已离开视野的玩具位置能否帮助后脚 |
| 2101 / 4 | `lead` | — | — | 有 | 536 | 近期重撞预警能否降低整腿冲击 |
| 2101 / 5 | `map-lead` | — | 有 | 有 | 576 | 地图与预警能否互补 |
| 4004 / 0 | `full` | 有 | 有 | 有 | 584 | 在地图和预警之上，锁点风险还有多少价值 |

### 单动作头

仿真使用 Isaac Lab Manager 环境，Newton MJWarp 物理 400 Hz，控制 50 Hz。[动作头](long_t1/foot_head.py)的输入经过 512、256、128 维隐藏层，每拍直接输出 12 个关节动作均值。正运动学（FK）提供当前足端位置，关节动作生成后不再叠加逆运动学落足修正。停车滤波、关节限幅与 PD 执行仍然保留。

```mermaid
flowchart TD
    sensor["本体与头部 ToF"] --> enc["LoNG 编码器与 SRU"]
    sensor --> odom["本体里程计与 GRU 修正"]
    odom --> cache["历史高度与支持度"]
    sensor --> cache
    cache --> select["几何与事件筛选"]
    enc --> select
    select --> lock["每脚锁定一个落点"]
    lock --> target["足端误差、有效位与相位"]
    lock --> risk["可选 · 锁定风险"]
    cache --> map["可选 · 地图上下文"]
    enc --> lead["可选 · 重撞预警"]
    enc --> head["单一动作头"]
    target --> head
    risk --> head
    map --> head
    lead --> head
    head --> motor["12 个关节目标"]
```

- **公共输入**包括 512 维循环特征、四脚各 2 维的锁点相对足端误差、4 个有效位和四脚共 8 维相位正弦余弦。误差在当前航向坐标系中计算，除以 6 cm 后限幅到 ±3。同一次摆动的锁点保持不变，足端误差随运动更新。
- **锁点风险**每脚提供扫掠路径风险和按样本支持量融合的事件风险。在锁定时取值，本次摆动保持不变。几何监督用于估计间隙与沿程风险，事件监督来自仿真中实际执行的动作及其整腿接触。
- **[地图上下文](long_t1/k_map.py)** 复用已对齐的历史 ToF 高度和支持度。每脚从 5×5 候选提取中心、前、后、左、右五个方向的几何风险和支持度。完全未知为 `0.5 / 0`，新鲜且平坦为 `0 / 1`。几何分数只表达高度与可见证据，不能当作已校准的碰撞概率。
- **[重撞预警](long_t1/k_lead.py)** 每拍为四条腿分别预测未来 80 至 120 ms 内的非地面重撞，时间窗右端不含 120 ms。标签取自玩具环境中去掉地面接触后的每腿峰值，不能确认具体碰撞对象。预警损失的梯度止于循环特征，未来接触力只用作训练标签。训练全程不依赖教师模型。

## 课程与达标条件

| 阶段 | 训练内容 | 每个窗口的门槛 |
|---|---|---|
| `park` | 空场前 1,000 轮采样 0.85–1.85 m 短程，此后目标 X 为 3.27 m。禁发落足指令 | 只统计全程，站稳率 ≥80% |
| `place` | 空场全程，每脚从中心外八邻域随机取一个指令，轴向间隔 3 cm | 站稳 ≥80%，已选点 2 cm 命中 ≥70%，覆盖 ≥90%，后脚干净命中 ≥60%。2 s 留出误差比 ≤0.80，至少 4,096 条有效区间 |
| `memory` | GRU 修正里程计，按估计位姿记录头部 ToF，保留 6 s 的空间证据。按落点间隙和整腿扫掠筛选候选 | 只统计玩具回合，实际站稳 ≥50%，零碰成功 ≥30%，覆盖 ≥40%，后脚干净命中 ≥20%，后脚有记忆证据 ≥50% |
| `field` | 加入实际执行结果的概率监督和候选排序，按所选组启用额外动作头输入 | 同 Memory，每窗还需至少 32 个正例和 32 个负例 |

每窗至少 512 个符合场景条件的结算回合，包含失败和超时，到采样批次结束时关窗。须连续通过两窗。除 Park 外，每窗还须至少 512 次选点配对和 512 次后脚运动触地。以上为训练阶段的准入条件。

- **停车**使用估计目标控制。进入 40 cm 内停止发新指令，已锁定摆腿仍可完成。位置和航向满足成功容差的 70% 时进入停车，超过 95% 时重新起步。时钟活动度平滑下降，采样后滤波抑制关节抖动。
- **站稳**由仿真测量判定。目标距离 ≤14 cm、航向误差 ≤0.10 rad、线速度 <0.15 m/s、偏航角速度绝对值 <0.30 rad/s，连续保持 100 个控制步。玩具场地单列实际站稳与零碰成功。
- **触地**取第一次加载时的位置，下一拍确认。四脚时钟 1.65 Hz，占空比 0.60，前左与后右同相。命中 2 cm 且摆腿、着地均干净时，保留实际加载相位的时序代价。命中率本身只看空间误差。
- **里程计**在 Park 和 Place 并行训练 GRU，修正增益为 0。Memory 和 Field 使用 0.25。
- **玩具**从 L0 四个开始，形状、位置和布局偏移随机化，最多 96 个。玩具环境占比按 10%、20%、50%、70%、85% 提升，其余环境复习空场。

## 监控与独立评估

```bash
python scripts/monitor_long.py --root runs/head --port 16010
```

[本机看板](http://127.0.0.1:16010/) 递归查找给定目录。两台机器没有共享存储时，分别在各自机器启动。看阶段、通过窗口数、到达率、站稳率和零碰成功率。落足同时看三项，避免只统计容易执行的指令。

| 指标 | 分子 | 分母 |
|---|---|---|
| `selected_coverage` | 已选且成功配对的触地 | 步行区运动触地，含拒选和漏配 |
| `selected_hit_rate_2cm` | 实际触地距锁定点 ≤2 cm | 已选且成功配对的触地 |
| `rear_clean_per_moving` | 后脚命中且摆腿、着地均未碰撞 | 后脚运动触地 |

`placement_hit_rate_2cm` 比较的是几何参考点。比较六组时统一训练采样量、评估场景和留出布局，并报告各自的碰撞次数、膝部重撞和失败原因。

```bash
CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.play --backend isaaclab \
  --device cuda:0 --checkpoint runs/head/common/place/passed.pt --scene toy_empty_full

CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.evaluate \
  --checkpoint runs/head/full/field/latest.pt --device cuda:0 \
  --scene toy_l0_4 --episodes 128 --seed 3029 --layout-seed 7429 \
  --random-shapes --dr-mode full
```

同一份 Field 权重在同一组布局再运行一次评估，加上 `--disable-event-ranking` 可单独关闭经验事件排序。该对照检验选点规则，六组实验检验动作头的输入。

回放使用 Isaac Lab 的停车、动作滤波与时钟状态。部署还需在 Actor 外同步实现里程计、深度处理、缓存与状态复位。训练通过后仍需验证留出布局、端到端时延和实机控制稳定性。

## 头部主 ToF

仅启用 `BASELINK/tof_main`，原生深度帧为 **288×190**（宽×高），10 Hz。在当前模型中，光心相对机身原点前移 286 mm、左右居中、下移 14 mm，向正前方下俯 7.5°。水平站立时，最近一排像素约在机身原点前 0.810 m 看到地面。前足正下方需要依赖历史信息。图示采用仿真参数，实机外参与视场仍需标定。

![主 ToF 的侧视、俯视与平地盲区](docs/figures/tof_main.svg)

[查看六个场景的原生深度帧](docs/figures/T1_tof_depth.png) · [相机定义](long_t1/isaac/camera.py) · [场景配置](long_t1/isaac/t1_env_cfg.py) · [Manager 任务项](long_t1/isaac/mdp)
