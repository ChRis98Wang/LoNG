# LoNG · T1 Precision

**从新版 Park 重新开始。** 旧残差 GRU 和采用旧奖励的 Park 只留作历史基线。用单卡或多卡联合训练公共模型，公共模型通过 Predict 后再从同一存档比较 Field。详见 [FMN 源码对照与复核](docs/FMNAudit.md)。 训练器会提前停下达标的预热模块。用完预算仍未达标时，它会保留诊断存档并停止，不会强行切换阶段。

[梯度核查](docs/ExperimentLog.md#precision-gradients) · [预热记录](docs/ExperimentLog.md#precision-warmup) · [训练入口](long_t1/isaac/precision_train.py) · [冻结预热](long_t1/isaac/precision_warmup.py) · [预热验收](long_t1/isaac/warmup_gate.py) · [运动验收](long_t1/isaac/precision_course.py) · [触地配对](long_t1/isaac/placement_tracking.py)

| 顺序 | 阶段 | 谁在控制机器人 | 训练内容 |
|---|---|---|---|
| 1 | `park` | LoNG 动作头 | 空场行走和停车 |
| 2 | `place` | 带落足指令的动作头 | 空场跟踪随机落点 |
| 3 | **`geometry`** | 冻结的 Place | 预热候选间隙和整腿扫掠风险 |
| 4 | `memory` | 使用几何选点的动作头 | 在随机玩具场利用空间记忆落足 |
| 5 | **`predict`** | 冻结的 Memory | 同时预热实际碰撞概率场和 K Lead，各自验收 |
| 6 | `field` | 六组单动作头 | 比较哪些输入能够减少碰撞、提高后脚精度 |

<a id="clock-run"></a>

## 当前建议 · 单卡 Park 加早期 IK 监督

[T1-20261229-IK 退火和验证](docs/ExperimentLog.md#clock-ik) · [T1-20261229-CLOCK 与 Toy 教师对照](docs/ExperimentLog.md#clock-gait) · [时钟步态输入](long_t1/clock_gait.py) · [回归测试](tests/test_clock_gait.py)

沿用 Walk → Brake → Full。启动一条从零开始的单卡试验，保留现有对照。先在训练机指定空闲物理卡 `GPU`，在已配置 Isaac Lab 3.1 的仓库根目录运行。

```bash
CUDA_VISIBLE_DEVICES="${GPU:?请先指定空闲卡}" python -u -m long_t1.isaac.precision_train \
  --root runs/clock_ik1/common --stage park --clock-gait --clock-ik --park-fmn \
  --device cuda:0 --num-envs 608 --epochs 3 --minibatches 4 --lr 2e-5 --iterations 50000
```

- `--clock-ik` 仅在 Park 训练早期给动作均值添加 IK 监督。第 1–100 轮权重 0.5，第 101–599 轮余弦衰减，第 600 轮起精确归零。提前进入 Full 时从首轮起关闭。看板的“归零轮次上限”是计划值，实际关闭看 `clock_ik_weight=0` 和 `clock_ik_off=1`。不再计算 IK 或记录 IK 损失。
- Actor 从第 1 轮起独立出动作，16 维时钟步态输入始终保留。省略 `--clock-ik` 并另选新目录可跑原时钟对照 `T1-20261229-CLOCK`。现有训练不受影响。
- `--clock-gait` 已启用 v5 控制。核对 `experiment_id=T1-20261229-IK`、`clock_gait=trot-v1`、`clock_gait_width=16`、`actor_condition_width=20`。监控器和训练器使用同一提交。
- `actor_gait_grad` 对应新增步态输入，`actor_phase_grad` 对应原相位。两者都是动作头第一层对应列的权重梯度范数。Park 的 `actor_command_grad` 只看尚未使用的落点列，预期为零。
- 保留原本的多卡入口，用 `--gpus` 指定空闲卡列表，每卡环境数由 `--num-envs` 指定。跨阶段用 `--through` 会自动传递时钟标志。分开启动下游阶段或使用 `scripts.train_head` 时，保持同样的 `--clock-gait`。不能从旧动作头加载新列。
- 本命令仅运行 Park。建议先检查 Full 的常规真值进 25 cm、进 14 cm、站稳率和动作限幅。独立全程评估使用 `python -m long_t1.isaac.evaluate --checkpoint runs/clock_ik1/common/park/latest.pt --scene toy_empty_full --dr-mode checkpoint --episodes 64 --seed 3029 --device cuda:0`，需在另一张空闲卡上显式选择设备。短距探针只验证 Brake。

<a id="park-approach-run"></a>

## 历史对照 · 单卡验证最后一步

[T1-20261228-APPROACH 记录](docs/ExperimentLog.md#park-approach)。保留原单卡对照和已暂停的四卡存档。选一张空闲卡，在新的输出目录从头启动一次 Park，暂不自动进入 Place。下例假定物理卡 1 空闲。

```bash
CUDA_VISIBLE_DEVICES=1 python -u -m long_t1.isaac.precision_train \
  --root runs/approach5/common --stage park --park-approach --park-fmn \
  --device cuda:0 --num-envs 608 --epochs 3 --minibatches 4 \
  --lr 2e-5 --iterations 50000
```

- 看到 `park_reward=park-v5`、`park_control=brake-v5`、`park_phase=walk`、`odo_gain=0` 才是本次起点。同时省略 `--park-approach` 和 `--clock-gait` 时走 v4。不要用旧目录或 `--source`。本次不混入近距练习。
- `--park-approach` 将剩余步频与目标平移速度分开。只要估计位置或航向仍需修正，时钟请求至少 0.60。目标平移速度继续随距离降低。估计进入 14 cm 且航向误差 ≤0.10 rad 时，时钟请求归零，保留原有 0.12 s 变化限制。奖励允许受扰回退后重新获得受控接近的进度奖励。
- `--park-fmn` 沿用现有的两窗留出验收，通过才在 Brake 序列边界重置并接管。按实际增益分开统计。未接管时继续解析控制。实验同时测试末段控制、接近奖励和有条件的 FMN 接管，不用单次结果估算三者各自的贡献。
- 看板使用同版本 `scripts/monitor_long.py` 与 `scripts/monitor_long.html`。先看常规局的真值与估计进 25 cm、估计进 14 cm、真实到达、锁停和连续站稳。最近点的距离偏差为同拍估计减真值，纵向里程偏差为正表示向目标方向多估。指令偏置单列。旧日志没有的指标保持空白。
- 按下方原有门槛验收。首次通过 Brake 后，继续检查 Full。用 `python -m scripts.park_probe --checkpoint runs/approach5/common/park/latest.pt --episodes 64 --seed 3029 --device cuda:0` 在空闲卡上独立检查普通短停，关注均值动作。该评估固定到 Brake，不能替代 Full 验收。

## 多卡一起训练一份模型

`precision_train --gpus` 在一台机器上调用 torchrun。每张卡一个 Manager 环境进程，每轮共同更新一个 Actor、Critic 和 FMN 里程计。多卡数与实验数无关。原有 `scripts.train_head` 仍然用于已通过 Predict 之后的独立 Field 对照。

以下在已安装 Isaac Lab 3.1、Newton 和 GPU 版 PyTorch 的环境中执行。卡号是示例，先检查所选卡空闲。命令会设置子进程的 `CUDA_VISIBLE_DEVICES`，在调度系统已分配 GPU 时用下方的外部 torchrun 入口。不要将不同训练指向同一输出目录。多卡任务使用新目录，无法在线加入已经运行的单卡进程。

```bash
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv

# 一轮通信与仿真短测，每卡最多 8 环境。存档不可用于正式训练。
python -u -m long_t1.isaac.precision_train --gpus 1,3,4,5 \
  --root runs/precision_multi/check --stage park --brake-drill --smoke --iterations 1

# 正式训练。加 --dry-run 可仅打印各阶段命令。
python -u -m long_t1.isaac.precision_train --gpus 1,3,4,5 \
  --root runs/precision_multi/common --stage park --through predict \
  --brake-drill --num-envs 512 --epochs 3 --minibatches 4 --lr 2e-5 --iterations 50000
```

- `--num-envs` 是**每卡**环境数，贯穿所有阶段。4 × 512 × 64 = 131,072 步/轮，3 遍 × 4 批仍为最多 12 次全局 PPO 更新。先按 512 留出通信显存，单卡历史 608 环境的 19.41 GiB 不能当作多卡峰值。若要严格对照原 608 环境总量，四卡用 `--num-envs 152`。每卡环境数必须是分批数的整数倍。大批次改变采样与优化比，比较相同环境步数下的到达、站稳、有效更新数和总墙钟时间。
- `--brake-drill` 单卡、多卡均可用。仅 Brake 重置时按 25% 概率抽取 X=0.20–0.45 m、航向 ±0.025 rad 的制动练习，其余仍用原分布。练习从 14 cm 目标圈外起步。练习会产生训练梯度，排除在常规回合统计、晋级窗口和正式验收之外。看板分列 `park_drill_settled` 和 `park_drill_episodes`，原始回合标记 `park_drill`。不加该参数就保留原分布。未放宽 2 s 停稳条件。
- 各进程使用 `seed + 全局 rank` 采样，共用布局库种子。PPO 每批合并优势统计和 KL，各卡统一接受或拒绝。梯度平均后再裁剪。FMN 每条序列留在本卡，监督权重与验证误差按实际有效数量合并。Geometry 和 Predict 由多卡采样，主进程汇总冻结特征并训练小头，保留每卡各自的训练及留出划分。此时主卡显存可能更高。
- 主进程写一套 `metrics.jsonl`、`episodes.jsonl`、`experiment.jsonl` 和存档。看板指向每阶段目录一次。核对 `world_size=4`、`num_envs_per_rank=512`、`num_envs=2048`、`samples=131072`。环境编号按进程偏移。主卡分段计时、显存只代表该卡，全局吞吐使用总步数。课程每轮统一结算，已开始的环境在下一次重置时换级。正式阶段仅通过验收才产生 `passed.pt`，未过门槛不会启动下一阶段。

### 外部 torchrun 与跨机

已有卡分配可以直接在相同的 Python 环境中运行 `python -m torch.distributed.run --standalone --nproc-per-node=2 -m long_t1.isaac.precision_train --root runs/pair --stage park --brake-drill --num-envs 512`。外部启动一次只跑一个阶段，不要再传 `--gpus` 或 `--through`。

若需要跨机共同训练，两机用同一版本代码、相同可见卡数、相同命令参数和同路径共享输出目录。确认两台机器能互通 NCCL、Gloo 和主节点端口。以下两机分别执行一次。需要先设置 `MASTER_ADDR` 为主机内网地址、`NODE_RANK` 为主机 0 或另一台 1，并设置各机的 `CUDA_VISIBLE_DEVICES` 选择本机两张空闲卡。跨机通信尚未实测。

```bash
python -u -m torch.distributed.run --nnodes=2 --nproc-per-node=2 \
  --node-rank="${NODE_RANK:?}" --master-addr="${MASTER_ADDR:?}" --master-port=29520 \
  -m long_t1.isaac.precision_train --root /mnt/cfs/wangshuai/precision_pair \
  --stage park --brake-drill --num-envs 512 --iterations 50000
```

## 先看直行能力

**T1-20261228-BRAKE4** 在单次 Park 训练内依次学习直行、短距停车、全程停车。每个子阶段都要连续通过两个互不重叠的窗口，每窗至少 512 个同阶段结算回合。达到轮数上限只保存诊断存档。FMN 在 Park 默认只接受独立监督。可选的提前接管对照见下文。

| 看板中的子阶段 | 怎么练 | 每窗怎么过 |
|---|---|---|
| `walk` 直行 | 5 s，方向参考点 X=1.80 m，航向 ±0.025 rad。保留轻扰动，关闭外力推扰 | 稳定前进 ≥70%，失败 ≤10% |
| `brake` 短距停车 | 14 s，X 在 0.65–1.65 m，航向 ±0.08 rad。恢复推扰，强物理和重视觉随机化概率分别为 10%、15% | 站稳成功 ≥60%，失败 ≤10% |
| `full` 全程验收 | 22 s，X=3.27 m，目标 Y 在 ±0.40 m 以内。恢复原空场随机化 | 站稳 ≥80%，通过后才生成 `park/passed.pt` |

直行看结束位置。沿目标方向净前进 ≥0.65 m、绝对侧偏 ≤0.15 m、绝对航向误差 ≤0.20 rad 且未失败才合格。正常走完 5 s 会记为 `timeout`，无需走到 1.80 m 或停住。提前停车成功仍需满足位置、航向和前进门槛。逐局看 `episodes.jsonl` 的 `park_forward_ok`。看板显示当前统计段的平均净前进、绝对侧偏，以及最近完成窗口的稳定前进率。稳定前进率为零时，负的净前进值表示机器人平均向后退。

同时省略 `--park-approach` 和 `--clock-gait` 时，在 `metrics.jsonl` 核对 `park_control=brake-v4`、`park_reward=park-v4`、`park_phase=walk`。晋级轮的 `park_next_phase` 表示下轮开始采用的课程，旧环境完成本局再换场。跨阶段旧回合保留在原始日志，按 `park_excluded_episodes` 排除出新阶段统计。停车阶段还显示到达且航向达标率、每局最长连续停稳时间的均值、真值位姿达标帧中未锁停的比例。详见[实验记录](docs/ExperimentLog.md#park-brake4)和[奖励说明](docs/FMNAudit.md#park-首阶段)。

### 先用同一份 Park 存档分清控制器和里程计的影响

在新代码目录里执行。把 `PARK_PT` 指向已有的 Park v3 或 v4 存档，须包含已更新的 FMN。以下评估在一张空闲卡上串行执行，开头固定一次权重副本，输出可以直接复制。不要用单独的旧 `toy_empty_brake` 场景代替正式 Brake 课程。

```bash
PARK_PT=runs/precision_multi/common/park/latest.pt
CUDA_VISIBLE_DEVICES=0 python -m scripts.park_ab --checkpoint "$PARK_PT" \
  --device cuda:0 --episodes 64 --seed 3029 --dr-mode clean
```

四组为 v3 / v4 分别使用解析里程计或 FMN。每组单独启动 Isaac Lab，使用相同初始条件的 64 个环境，各取首局。用正式短距目标和 14 s 截止时间，关闭额外近距练习。先比较已锁停帧的分子与分母、最长连续停稳时间、配对新增和丢失的站稳局数，再看失败率。若各组位姿达标局都很少，不能仅凭锁停比例选方案。此试验使用冻结策略，无法验证新奖励能学到什么。再以 `--dr-mode checkpoint` 检查带扰动的表现。不同组提前终止会改变后续随机序列，扰动只保证初值配对。

**历史 v4 训练对照**。当前先跑上方的单卡末段实验。下例仅供复现实验，使用一组四卡。两种配置各用独立目录。只有同权重评估支持提前用 FMN 时，才安排第二条。请选择空闲物理卡，同一组卡不要同时执行两条。

```bash
python -u -m long_t1.isaac.precision_train --gpus 2,3,4,5 \
  --root runs/brake4/common --stage park --through predict \
  --brake-drill --num-envs 512 --epochs 3 --minibatches 4 --lr 2e-5 --iterations 50000

python -u -m long_t1.isaac.precision_train --gpus 2,3,4,5 \
  --root runs/brake4_fmn/common --stage park --through predict \
  --brake-drill --park-fmn --num-envs 512 --epochs 3 --minibatches 4 --lr 2e-5 --iterations 50000
```

`--park-fmn` 只在 Brake 尝试一次提前接管。连续两次完整的留出报告都须满足[实验阈值](long_t1/isaac/park_fmn.py)。每次的 2 s、8 s 均须有至少 4,096 个有效片段，平移均值均不超过解析的 80%，同时分别不超过 3、7 cm，航向误差均值分别不超过 0.03、0.05 rad。两个时间跨度的片段可能重叠。报告缺项或未通过时连续计数归零。没有新报告的轮次不重复计数。若提前进入 Full 则跳过切换。

切换发生在完整监督段结束、下一轮采样之前。所有卡同步重置环境、策略隐藏状态和里程计，清空 Brake 验收计数。中断的回合不计入结算。保留网络权重、优化器状态和 ToF 随机化进度。开关只改变使用估计增量的来源，不修改 FMN 的特征、损失和梯度截断。看板中 `park_fmn_windows` 记录达标次数，`park_fmn_switch` 标记切换轮，实际控制看 `odo_gain`。未达到阈值时继续解析控制。

### 分开检查 Park 动作采样与环境扰动

[T1-20261228-PARK-PROBE 实验记录](docs/ExperimentLog.md#park-probe)。若冻结评估连到达都很少，先用这个入口定位，再决定是否训练。无需切换里程计或重启训练。以下两条命令用同一张空闲卡串行执行，先核对单卡第 2750 轮，再复查四卡第 1620 轮。变量指向当时保存的两份权重快照。轮次与权重不符时会在仿真前退出。

```bash
CUDA_VISIBLE_DEVICES=2 python -m scripts.park_probe \
  --checkpoint "$SINGLE_PT" --expected-iteration 2750 --seed 3029 --episodes 64 --device cuda:0
CUDA_VISIBLE_DEVICES=2 python -m scripts.park_probe \
  --checkpoint "$MULTI_PT" --expected-iteration 1620 --seed 3029 --episodes 64 --device cuda:0
```

每次固定一份权重、原控制器与原里程计增益。每组新开 Isaac Lab 进程，使用普通 Brake 目标（X 0.65–1.65 m，航向 ±0.08 rad，14 s），每个环境只统计首局，排除近距练习。结果在终端直接复制，临时快照和逐局中间文件在结束时删除。

| 环境 | mean | sample |
|---|---|---|
| clean | 动作均值，先对照同权重原控制的 clean A/B | 按存档高斯策略逐拍采样 |
| checkpoint | 动作均值，使用存档扰动进度 | 同一采样规则，使用存档扰动进度 |

- 配对以首组记录的目标为准。四组按环境编号检查目标位置和航向。同一种扰动配置下还核对初始状态摘要。动作采样有独立随机数流。提前重置等情况可使后续扰动不同。冻结采样不等同于含持续更新、分阶段和不同目标分布的训练窗口。
- 先看同一行采样动作相对均值动作新增和丢失多少到达局，再同列对比扰动设置。若只有采样动作明显改善，检查确定性步态与收步。若同列相差明显，继续分解动力学、观测和目标偏置。不能把随机动作直接作为部署方案。
- 40 cm 用同一动作前的真值与 Actor 估计，25 cm 真值和正式到达取动作后记录。估计距离进圈未要求航向。比较最近点的纵向剩余和绝对侧偏，纵向为负表示已越过目标投影。完整超时局的末两秒净靠近等于第 12 s 距离减第 14 s 距离。圈外锁停统计动作前真值距离大于 14 cm 时的锁停请求，包含锁停后又移出圈的情况。
- 若两种动作都很少到 40 cm，先查接近段。若多能到 25 cm 却很少到达，检查纵向停止位置、侧偏和里程计偏差。到达后才区分航向、锁停、速度、转速和保持中断。站稳成功仍须满足连续 2 s。

### 用已有日志查短距停车

在新版代码目录里运行下方命令。参数中目录指向已有 `metrics.jsonl` 和 `episodes.jsonl` 的 Park 训练目录。脚本只读取已写完的连续轮次，在终端打印可复制文本。无需加载存档或重启训练。省略 `--end` 可检查最新 100 轮。

```bash
python scripts/audit_toy.py runs/park_walk/common/park --park-window 100 --end 2750
```

- 先看各目标距离组的到达数和最近距离，再看已进入位姿容差的回合能否停住。真值位姿达标要求位置误差 ≤14 cm、航向误差绝对值 ≤0.10 rad 且本拍未失败。
- `moving` 为真表示动作前的估计位姿没有锁停。v3 初次锁停要求估计距离 ≤9.8 cm、航向误差绝对值 ≤0.07 rad。v4 使用 ≤14 cm 和 ≤0.10 rad。锁停表示请求时钟降至零，关节仍有残差控制。仍在运动、是否已锁停和任务是否成功要分别判断。
- 新版逐帧统计估计距离超限、航向超限、两者同时超限，以及真值速度和转速的超限组合。按正式目标、近距练习和实际里程计增益分开。旧数据只能从首次位姿达标和最近点快照检查估计误差，两个快照可能重合。对照动作前的估计值与动作后的真值时有一拍时差。速度或角速度超限按动作后真值统计。停稳中断原因可重叠。
- 更新监控进程后，同一段 Brake 或 Full 的卡片、复制文本和 TSV 会补充达标局数、这些局的平均最长连续停稳秒数、达标帧中的已锁停帧数、站稳局数。解析输入用训练器原始逐轮日志，不要把四舍五入的导出百分比当作精确计数。

## 训练公共模型

使用已安装 Isaac Lab 3.1、Newton 1.9、MJWarp 4.1 和 PyTorch 的 Python 3.12 环境。两台服务器使用同一份代码。以下示例在新目录检出代码，保留已有训练目录和存档。

```bash
git clone --single-branch --branch feat/precision-first-v20 \
  https://github.com/ChRis98Wang/LoNG.git LoNG-park-walk
cd LoNG-park-walk
```

先确认空闲卡。下例用物理 GPU 2 示范，进程内设备为 `cuda:0`。第一条单独执行 Park，第二条仅在新版 Park 产生正式 `passed.pt` 后执行。使用新的输出目录，不能使用旧存档，包括 `c1017de` 和 `19616aa`。

```bash
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/park_walk/common --stage park --num-envs 608 --device cuda:0 --iterations 50000

CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/park_walk/common --stage place --through predict \
  --geometry-limit 500 --predict-limit 1000 --device cuda:0 --iterations 50000
```

如需全程自动衔接，**改用**下面的单条命令。它从零训练，不要与上面两条共用已有输出。

```bash
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/park_walk/common --stage park --through predict \
  --geometry-limit 500 --predict-limit 1000 --device cuda:0 --iterations 50000
```

`--iterations` 是每个 PPO 阶段的上限。Geometry 单独最多 500 轮，Predict 两个头共享最多 1,000 轮。每次跨阶段都在新进程重建模拟器、PPO 优化器和运行状态，保留 GRU 权重与监督优化器状态，读取前一阶段的 `passed.pt`，要求新阶段输出目录为空。旧 Memory 和 Field 没有新预热验收记录，不能用来跳过预热。

## 三个预测模块怎样验收

预热只跑 L0 随机四玩具。默认 544 个环境中，435 个使用物理布局 0–5 训练，109 个使用布局 6–7 验收。每次重置都保留分组并随机平移布局。Geometry、Predict 的布局种子分别为 `--layout-seed` 加 10,001 和 20,001。沿用同一个基础种子，避免与上游运动策略的训练布局重复。

两个阶段均冻结源策略和 GRU，不做 PPO。Geometry 由 Place 执行随机邻近指令，训练中的几何头不能拒绝这些指令。Predict 由 Memory 的几何筛选器决定落点，概率场和预警在旁路学习。留出环境只计分，不更新梯度或落点执行计数。

| 模块 | 累计有效更新轮数下限 | 每个留出窗口的样本下限 | 合格条件 |
|---|---:|---|---|
| 几何预测 | 100 | 已知候选中危险格 ≥128，安全格 ≥2,048 | 已知格 ≥25%，后脚已知格 ≥15%。间隙 MAE ≤18 mm，扫掠 Brier ≤0.10。安全格接受率 ≥70%，危险格拒绝率 ≥30% |
| 碰撞概率场 | 150 | 已执行落点的碰撞正例 ≥32，干净负例 ≥512 | Brier 技能分数 >0，正例预测提升倍数 ≥1.25，预测均值误差在下述容差内 |
| K Lead | 150 | 有效腿窗的重撞正例 ≥32，负例 ≥512 | 与概率场相同，按预警腿窗独立计算 |

- **每个窗口至少 25 个有效更新轮次**，每轮 64 步。样本不足时继续累积。完整窗口不重叠，连续两窗达标才通过，失败一窗则连续计数清零。Predict 先通过的头立即冻结，两个头都通过才放行。
- 为**防止全部拒选**，几何验收只在有观测支持的候选上区分安全与危险。间隙至少 10 mm 且路径风险低于 0.35 才算安全。安全接受率和危险拒绝率要同时达标。
- 为**防止恒定预测**，记窗口实测正例率为 `p`，Brier 技能分数为 `1 − Brier / [p(1−p)]`，正例提升倍数为正例上的平均预测概率除以 `p`。全部有效样本的平均预测概率与 `p` 的差不得超过 `max(0.0005, 0.5p)`。仅靠输出常数无法通过。

**在看板或各阶段的 `metrics.jsonl` 中查看进度。** 重点关注 `warmup_status` 和 `warmup_geometry_*`、`warmup_event_*`、`warmup_lead_*`。状态 `training` 表示训练中，`passed` 表示该阶段通过，`exhausted` 表示预算耗尽，`smoke` 仅用于连通性短测。超限时先看正负样本量、后脚证据和未通过的指标。需要重跑时使用新目录和前一阶段的正式达标文件。诊断用的 `latest.pt` 与短测结果不作为晋级凭据。

## 从同一份 Predict 选择 Field 对照

确认 `runs/park_walk/common/predict/passed.pt` 已生成。两台服务器都要读取**同一份**文件。如果路径不同，分别设置 `export PREDICT_PT=/实际路径/common/predict/passed.pt`。可先用 `sha256sum` 对比文件摘要。下列命令去掉 `--launch` 只预览。[启动器](scripts/train_head.py)会在正式启动前核验存档、GPU 占用和输出目录，不会停止旧任务。

**4004** 使用 GPU 2 和 0。

```bash
python -m scripts.train_head --host 4004 --root runs/park_walk \
  --source "${PREDICT_PT:-$PWD/runs/park_walk/common/predict/passed.pt}" --launch
```

**2101** 首轮仅使用 GPU 1、5，暂缓单独 Map、Lead。

```bash
python -m scripts.train_head --host 2101 --only risk map-lead --root runs/park_walk \
  --source "${PREDICT_PT:-$PWD/runs/park_walk/common/predict/passed.pt}" --launch
```

核对启动器打印的 Predict SHA256、各进程 PID、`runs/park_walk/<组名>/console.log` 和 `runs/park_walk/<组名>/field/metrics.jsonl` 的首轮更新。若某台服务器只跑部分组，可追加 `--only` 和该机的组名，例如在 4004 加 `--only full`。单独调用 `precision_train --stage field` 时，默认使用 `full`。Field 首次达标保存 `passed.pt` 后继续训练到上限。

默认空场 608 个并行环境，玩具阶段 544 个环境。每轮 64 步，PPO 3 遍、每遍 4 批，初始学习率 2e-5。20 GiB 是显存规划目标，实际占用需在训练机测量。若需减小显存占用，可统一加 `--num-envs 512`，保持六路采样量可比。

## 六组究竟比较什么

所有组都使用同一套传感器、相位时钟、里程计、历史地形查询、几何筛选和经验事件排序。下表的「风险」「地图」「预警」指**额外直接送入动作头的信息**。Field 前 200 轮将 `field_gain` 从 0 逐步提高到 1，同步引入事件重排序与动作头附加输入。即使是 `target` 组，也保留事件重排序。表中为动作头第一层的实际输入维数。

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
    sensor --> odom["本体映射与 FMN 平面里程计"]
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

### 哪些梯度能通过

策略读取已锁定的落点和预测值，PPO 更新负责使用这些输入的动作头、SRU 和传感器编码器。几何、实际碰撞、重撞预警都读取截断梯度的 SRU 特征，分别用自身标签学习。一次小批次中，如果某个头没有有效标签，它的参数和 Adam 状态都保持不变。全负例仍有监督意义，但仅有负例无法通过预热验收。

预热时在 `metrics.jsonl` 查 `warmup_geometry_optimizer_steps`、`warmup_event_optimizer_steps`、`warmup_lead_optimizer_steps`。正式训练按启用模块记录 `geometry_optimizer_steps`、`event_optimizer_steps`、`lead_optimizer_steps`。这些是该轮每个模块的实际小批次更新数。验收考察的有效轮数每轮最多增加一次。[查看逐项测试与限制](docs/ExperimentLog.md#precision-gradients)。

## 四个 PPO 阶段的达标条件

| 阶段 | 训练内容 | 每个窗口的门槛 |
|---|---|---|
| `park` | 先过直行、短停两关，再到 X=3.27 m 全程验收。禁发落足指令 | 只统计全程，站稳率 ≥80% |
| `place` | 空场全程，每脚从中心外八邻域随机取一个指令，轴向间隔 3 cm | 站稳 ≥80%，已选点 2 cm 命中 ≥70%，覆盖 ≥90%，后脚干净命中 ≥60%。2 s 留出误差比 ≤0.80，至少 4,096 条有效区间 |
| `memory` | GRU 独立估计平面增量，按估计位姿记录头部 ToF，保留 6 s 的空间证据。按落点间隙和整腿扫掠筛选候选 | 只统计玩具回合，实际站稳 ≥50%，零碰成功 ≥30%，覆盖 ≥40%，后脚干净命中 ≥20%，后脚有记忆证据 ≥50% |
| `field` | 加入实际执行结果的概率监督和候选排序，按所选组启用额外动作头输入 | 同 Memory，每窗还需至少 32 个正例和 32 个负例 |

每窗至少 512 个符合场景条件的结算回合，包含失败和超时，到采样批次结束时关窗。须连续通过两窗。除 Park 外，每窗还须至少 512 次选点配对和 512 次后脚运动触地。以上为训练阶段的准入条件。

- **停车**使用估计目标控制。进入 40 cm 内停止发新落足指令，已锁定摆腿仍可完成。v4 在估计距离 ≤14 cm 且航向误差绝对值 ≤0.10 rad 时请求停止步态，越出范围可重新修正。旧存档保留原控制器。时钟活动度平滑下降，采样后滤波抑制关节抖动。
- **站稳**由仿真测量判定。目标距离 ≤14 cm、航向误差 ≤0.10 rad、线速度 <0.15 m/s、偏航角速度绝对值 <0.30 rad/s，连续保持 100 个控制步。玩具场地单列实际站稳与零碰成功。
- **触地**取第一次加载时的位置，下一拍确认。四脚时钟 1.65 Hz，占空比 0.60，前左与后右同相。命中 2 cm 且摆腿、着地均干净时，保留实际加载相位的时序代价。命中率本身只看空间误差。
- **里程计**在 Park 默认以影子模式独立监督，gain=0。使用 `--park-fmn` 且实际切换后为 1。Place 沿用 Park 验收时的增益。Geometry 起 gain=1，GRU 独立给出平面增量。只允许 0 或 1。Geometry、Predict 冻结 GRU。Memory、Field 继续监督。每 8 轮 PPO 才有一段新的 512 拍验证数据。
- **玩具**在 Memory 和 Field 从 L0 四个开始，形状、位置和布局偏移随机化，最多 96 个。玩具环境占比按 10%、20%、50%、70%、85% 提升，其余环境复习空场。

## 监控与独立评估

```bash
python scripts/monitor_long.py --root runs/park_walk --port 16010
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
  --device cuda:0 --checkpoint runs/park_walk/common/place/passed.pt --scene toy_empty_full

CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.evaluate \
  --checkpoint runs/park_walk/full/field/latest.pt --device cuda:0 \
  --scene toy_l0_4 --episodes 128 --seed 3029 --layout-seed 7429 \
  --random-shapes --dr-mode full
```

同一份 Field 权重在同一组布局再运行一次评估，加上 `--disable-event-ranking` 可单独关闭经验事件排序。该对照检验选点规则，六组实验检验动作头的输入。

回放使用 Isaac Lab 的停车、动作滤波与时钟状态。部署还需在 Actor 外同步实现里程计、深度处理、缓存与状态复位。训练通过后仍需验证留出布局、端到端时延和实机控制稳定性。

## 头部主 ToF

仅启用 `BASELINK/tof_main`，原生深度帧为 **288×190**（宽×高），10 Hz。在当前模型中，光心相对机身原点前移 286 mm、左右居中、下移 14 mm，向正前方下俯 7.5°。水平站立时，最近一排像素约在机身原点前 0.810 m 看到地面。前足正下方需要依赖历史信息。图示采用仿真参数，实机外参与视场仍需标定。

![主 ToF 的侧视、俯视与平地盲区](docs/figures/tof_main.svg)

[查看六个场景的原生深度帧](docs/figures/T1_tof_depth.png) · [相机定义](long_t1/isaac/camera.py) · [场景配置](long_t1/isaac/t1_env_cfg.py) · [Manager 任务项](long_t1/isaac/mdp)
