# T1-20261226-08 · 把一轮约 10 秒拆开测

保留 Isaac Lab Manager、Newton、288×190 头部主 ToF、50 Hz 控制、双 Critic、原奖励、KL 门和课程。先做相同检查点的运行效率对照，再单独测新策略。没有修改正在训练的工作树或进程。

## 分支与复用范围

| 原分支与提交 | 新分支 | 适用任务 |
|---|---|---|
| `feat/long-toy-footholds` · 7c8a66f | [feat/long-spatial-lock](https://github.com/ChRis98Wang/LoNG/tree/feat/long-spatial-lock) | Probability、Clearance、Swing、Direct、PFF15。旧任务续训时保持原控制模式 |
| `feat/long-risk-foothold` · 724b751 | [perf/long-risk-08](https://github.com/ChRis98Wang/LoNG/tree/perf/long-risk-08) | LoNG Risk |
| `feat/toy-task-fmn-dr` · 6c15f43 | [perf/task-fmn-08](https://github.com/ChRis98Wang/LoNG/tree/perf/task-fmn-08) | Task FMN |

`feat/long-pff-15mb` 的 558b3d3 在本次涉及的已有训练源码上与 7c8a66f 一致。保留检查点内的方法和设置。严禁把 Task FMN 的检查点直接套到 Risk 或另一种落足头上。若机器上有额外改动，先以训练时实际的版本做基准。

## 先试一张空闲卡

两次运行均从同一个已保存、已停止写入的检查点开始。不要在正训练的目录切分支。示例用环境变量传入空闲物理卡号和检查点绝对路径。默认按 Clearance 演示，Risk 或 FMN 使用表中对应的提交和分支。请从 LoNG 仓库根目录执行，使用已安装 Isaac Lab 和 Newton 的同一环境。

```bash
(
set -eu
: "${GPU:?set GPU to an idle GPU index}" "${CKPT:?set CKPT to an absolute checkpoint path}"
BASE=7c8a66f
BRANCH=feat/long-spatial-lock
git fetch origin "$BRANCH"
NEW=$(git rev-parse FETCH_HEAD)
OUT=$(mktemp -d "$PWD/../long-ab-XXXXXXXX")
echo "A/B directory $OUT"
cp "$CKPT" "$OUT/start.pt"
git worktree add --detach "$OUT/a" "$BASE"
git worktree add --detach "$OUT/b" "$NEW"
for side in a b; do
  (cd "$OUT/$side" && CUDA_VISIBLE_DEVICES="$GPU" LONG_PROFILE_EVERY=10 \
    python -m long_t1.isaac.toy_train --resume "$OUT/start.pt" \
      --device cuda:0 --iterations 120 --out "$OUT/run-$side")
done
(cd "$OUT/b" && python -m scripts.bench_iterations "$OUT/run-a" "$OUT/run-b" --last 100)
)
```

两次按顺序启动。若 `git` 是浅克隆且找不到旧提交，需要先补齐对应历史。预热 20 轮，后 100 轮比较同卡耗时。用独立目录并保留原始检查点，恢复会重置仿真与循环状态，无法保证轨迹完全一致。相同迭代号、方法、阶段、等级、采样量、更新次数、早停标志和实际采纳样本数相同的行才计算配对中位数。卡型号、频率、进程竞争和学习率也要核对。配对太少时延长窗口。跨阶段时按阶段再比一次。旧日志缺字段时用各侧汇总，不填假零。

只看已有日志可运行 `python -m scripts.bench_iterations /绝对路径/训练目录 --last 100`。输出到终端，监控器可直接复制文本。分段计时默认关闭，旧进程无需重启就可以统计已写入的字段，未记录的分段无法补算。

## 实际改动

| 位置 | 做法 | 约束 |
|---|---|---|
| 空场真值 | walk、brake、full 直接计算机身相对平面高度和足端间隙。512×64 少查 77,594,624 个真值点 | 玩具阶段和混合过渡使用完整查询，保留真实接触力和失败条件 |
| 视觉 | 保持 10 Hz 曝光与 50 Hz 读取，排除不可能到达的延迟包。同位姿的干净 Critic 观测省去一次重投影 | 保留延迟、丢帧、局部重置以及不同环境的曝光位姿 |
| 策略 | 批量处理原始和镜像特征，把 SRU 无跨步依赖的线性层、归一化与残差移出时间循环 | 递推门、逐步终止掩码与镜像损失保留。PFF15 保留自身的记忆执行路径 |
| 终值与日志 | 成功和超时属于截断。在复位前保存观测及 Critic 状态，每轮统一估值。整轮回合日志只打开一次 | 失败不自举。保留每个回合及逐条 JSONL 格式 |
| PPO | 分组裁剪继续独立算范数，只合并非有限值检查和日志回传 | 每个已接受小批的梯度检查标量读取从 4–5 次降为 1 次。KL 判定仍逐批执行 |

`collect_s` 和 `update_s` 是相邻训练区间。前者含策略、环境、截断快照和终值估计。环境内包含 ToF、地形真值、物理、奖励和自动复位，不能重复相加。CUDA 事件只测当前流的区间及其依赖，不能把剩余时间全归为物理。`previous_iter_wall_s` 测相邻轮起点，含前一轮日志、存盘和同步。首轮和最后一轮没有完整的相邻间隔。比较时同时看采纳样本/秒、KL、显存峰值和到达、站稳、失败，不能通过少更新来换速度。

## 已测边界

单线程 CPU，512 环境，3 对预热和 9 对交替计时。仅空场真值与间隙计算的中位数为 344.2069 → 0.4156 ms/步，包含将展开的地形张量物化。六个返回值逐元素一致。可运行 `python -m scripts.bench_empty --num-envs 512`，或增加 `--device cuda:0` 在空闲 GPU 测这部分。这里不含相机、物理或 PPO，不能乘以 64 估算 GPU 收益。

CPU 的 H512 合成前后向，独立 Risk 与 Task FMN 各测 5 对、T=16、B=2，进程时间中位分别为 489.40 → 404.30 和 524.14 → 435.33 ms。另测空间版 T=64、B=4，墙钟中位 2838.46 → 2323.01 ms。同条件的无风险基础版 2604.31 → 2658.71 ms，慢约 2%。分组裁剪的 CPU 小批测试也未显示提速。未实测 2101 或 4004 的 GPU 轮耗时、显存、收敛或上机。建议以配对轮耗时下降至少 10%、有效采纳样本/秒提高、任务指标和显存可接受为推广条件。
