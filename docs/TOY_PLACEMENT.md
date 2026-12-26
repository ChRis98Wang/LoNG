# T1 在玩具之间精确落足

四个独立实验共用一个 Isaac Lab 3.1 Manager 环境。保持同一底层任务、单终点指令、奖励、相位、ToF 和 PPO 预算，只切换落足预测和动作修正方式。目标是在保持前进的同时，把脚放进空隙，减少摆动和触地期间的玩具接触。

## 选择实验

| 参数值 | 每足输出 | 选择规则 | 优先观察 |
|---|---|---|---|
| `probability` | 25 个落地几何相交概率 | 剔除预测风险 ≥35% 的候选，最小化风险与偏移代价之和 | 危险点被当作安全点的比例 |
| `clearance` | 25 个带符号水平净距 | 要求至少 10 mm，优先达到 25 mm，再考虑离标称点的距离 | 后轮贴边、净距误差 |
| `swing` | 25 个落地风险和 25 个含摆腿路径的风险 | 取两路最大风险，再按概率方案选点 | 跨玩具时擦碰、摆动阶段接触率 |
| `direct` | 连续 Δx、Δy 与有合格点的置信度 | 直接回归几何参考偏移，置信度 ≤50% 时关闭修正 | 多个空隙之间的平均预测是否落在玩具上 |

原 Risk 分支预测 27 × 20 的格心占用。这里先定义每足能尝试的 25 个位置，再用该足的形状判断相交。四个实验都替换旧 Risk 修正路径，不能与 `--risk-weight` 混用。未指定新参数时仍能运行旧 Risk。训练器拒绝在续训时更换方法，尤其注意 `probability` 与 `clearance` 的输出形状相同但含义不同。

## 启动与续训

从仓库根目录运行。使用 Python 3.12、CUDA 版 PyTorch、Isaac Lab 3.1、Newton 1.9、MJWarp 4.1。

```bash
python -m pip install -e '.[lab,test]'
python -m pytest -q
python scripts/train_placements.py --gpus 0,1 --dry-run
```

多卡任务独立训练，单卡也可以顺序运行。例中给出 3 张卡，第 4 个任务等任意卡空闲后自动开始。每张卡用 128 个环境作为首轮吞吐和显存检查的起点。先检查实际 `samples_per_s`、`peak_cuda_mib`、`optimizer_steps` 和 `kl_stop` 再增加并行数。

```bash
CUDA_VISIBLE_DEVICES=2,4,7 nohup python -u scripts/train_placements.py \
  --gpus 0,1,2 --envs 128 --steps 64 --minibatches 4 \
  --iterations 50000 --seed 2026 --layout-seed 2026 \
  --out runs/placements > placements.log 2>&1 &
tail -F placements.log
```

日志、指标、权重分别在 `runs/placements/<方法>/train.log`、`metrics.jsonl`、`latest.pt`。调度器拒绝覆盖非空输出目录。可用 `--methods swing probability` 只启动两种方法。已有 CUDA 可见列表时，`--gpus` 指列表内的逻辑编号。每个子进程只看到自己的卡，内部为 `cuda:0`，没有跨卡梯度同步。

单独启动一个实验及其后续续训。第二条命令在前一个进程结束后执行，轮数为追加值。

```bash
CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.toy_train \
  --foothold-method swing --scene curriculum --device cuda:0 \
  --num-envs 128 --steps 64 --minibatches 4 --iterations 2000 --out runs/swing_one
CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.toy_train \
  --resume runs/swing_one/latest.pt --device cuda:0 --iterations 500
```

## 如何比较

用相同轮次的权重、相同场景、随机种子和域随机化强度评估。在每个等级只用一张固定训练布局的情况下，必须把新布局单独列出，避免把记住地图当作泛化。下例在三张留出布局上分别测试。

```bash
set -e
for method in probability clearance swing direct; do
  for layout in 9481 9482 9483; do
    CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.evaluate \
      --checkpoint "runs/placements/$method/latest.pt" \
      --scene toy_l11_96 --seed 3029 --layout-seed "$layout" \
      --episodes 64 --dr-mode full --device cuda:0 \
      --output "runs/compare/$method-$layout.json"
  done
done
```

先看 `zero_collision`，即到达后站稳且全程零碰撞的回合比例。默认任务的 `success_rate` 允许最多两次轻触、峰值不超过 60 N。还要对照到达率 `reached` 和超时率 `timeout_rate`，避免不动的策略看起来很安全。

| 闭环指标 | 统计口径 |
|---|---|
| `placement_error_mm` | 有效参考足的首个触地点与离地时锁定参考点之间的平均水平误差 |
| `placement_coverage` | 有效参考足数 / 移动命令下完成的落足数 |
| `placement_hit_rate_2cm` | 误差 ≤2 cm 的比例，分母为有效参考足 |
| `placement_clean_hit_rate_2cm` | 满足 2 cm 且该足在摆腿和触地期间均未碰玩具，分母为有效参考足 |
| `placement_clean_per_moving` | 同样的无碰撞命中数 / 移动命令下完成的全部落足数 |
| `placement_swing_contact_rate`、`placement_landing_contact_rate` | 两个阶段分别发生碰撞的足次 / 全部完成的足次，两个事件可以重叠 |

没有对应分母时省略比率。跨实验汇总时先累加计数再相除。2 cm 是计分阈值。拿不到参考点或不走路时，不应报告零误差。

## 训练监督和动作生成

1. **感知与记忆**。头部主 ToF 以 10 Hz 输入 288 × 190 光轴深度，转换为 40 × 30 高度和可见性。视觉 256 维与本体 47、相对终点 5、相位 8、时序 2 拼成 318 维，进入 512 维 SRU。主动作头输出 12 个关节指令。策略每秒更新 50 次。
2. **候选位置**。按 FL、FR、RL、RR 的默认足心建立 5 × 5 网格，间距 30 mm，每轴 ±60 mm。中心加上 0.15 s 的估计速度前馈和 20 mm 的目标方向偏置，合计每轴限制 ±60 mm。候选集只限定局部搜索范围，未逐点做全身动力学可达性证明。
3. **几何标签**。前足采用半径 22 mm 的球，后轮采用半径 70 mm、半宽 15 mm 的圆柱，轮轴近似平行车道横向。对每个玩具按高度计算足印相交区域，取并集。落点 x、y 各自服从独立的 ±10 mm 均匀扰动，计算相交面积占比。净距为有符号水平距离，截断至 ±80 mm。两种标签只使用仿真几何，均未用真实触地数据校准。
4. **路径标签**。从当前足心到候选点水平线性插值，竖向在直线上增加峰值 65 mm 的抛物线，检查 7 个内部点。任一点相交则路径标签为 1，否则保留端点风险。真实腿轨迹、轮轴倾斜、点间碰撞和小腿扫碰都可能导致误差。
5. **训练参考**。四组用同一端点规则。只考虑相交概率 ≤10% 且净距 ≥10 mm 的点。偏移代价为平方距离除以 (60 mm)²，另加 0.6 倍的 25 mm 相对净距不足量。取代价最小的一个点。没有合格点则标为无参考。退出支撑时锁定车道坐标，防止目标随机身移动。这个参考在训练中用于计分和监督，部署时不传入策略。
6. **损失和梯度**。额外预测损失权重 0.5。概率与摆腿用 BCE，净距用归一化 Smooth L1，直接偏移用有效足 Smooth L1 加 0.25 倍有效性 BCE。预测损失更新预测头和共享主干。动作路径对选点输入停止梯度，PPO 更新主动作路径与每腿的 3 × 2 修正矩阵。另保留双时间尺度 PPO、地形重建和镜像损失。
7. **有界修正**。用默认姿态的阻尼雅可比逆把水平偏移转为关节修正，再叠加可学习矩阵。按步态相位与置信度渐入渐出，归一化动作修正每关节最多 ±0.20。无合格预测时仅保留主动作，该回退不保证安全。仿真参考点在离地时锁定，Actor 每步重新预测，可能切换落点。
8. **真实接触**。按 50 Hz 检测支撑，连续两帧低于 2 N 确认离地，首次高于 5 N 后下一帧仍有至少 2 N 才确认触地。误差使用首次受力位置，避免滚动改变计分。按 400 Hz 接触历史扣除地面分量，各足玩具峰力大于 0.5 N 记碰撞。仅在有效落地时扣除 0 到 0.01 的逐足误差代价，误差从 2 cm 到 10 cm 线性增长。未确认的最后一次触地不进入足次分母，全身碰撞仍由原任务统计。

### 训练中如何排查预测头

- 同看 `placement_endpoint_mean`、`placement_endpoint_target`、`placement_endpoint_brier` 和 `placement_false_safe`。最后一项统计几何标签大于 0.5 的候选里，预测小于 0.35 的比例。起点空地可能全是负样本，此时不报告该比率。
- `placement_head_grad` 检查预测监督，`placement_action_grad` 检查动作修正。预测全部被过滤、修正偏移全零或步态没有启动时，后者可以为零。结合 `placement_accept`、`placement_danger_fraction` 和真实位移判断。
- `placement_choice_error_mm` 比较预测偏移和当前几何参考。闭环真实触地看 `placement_error_mm`。预测头误差小也可能发生足端跟踪失败。
- 标签表按车道共享。12 张布局默认约 61 MiB，摆腿模式约 92 MiB。2.5 mm 是监督查表分辨率，当前策略的视觉栅格仍为 50 mm。训练参数量、显存和吞吐要分别实测。

## 几何可行性检查

```bash
python -m scripts.placement_survey --scene toy_l11_96 --seeds 9481 9482 9483
```

三张布局，每张 91 × 9 个假设机身位置，朝向沿车道，假设速度 0.20 m/s。每条腿单独筛选起脚净距至少 10 mm 的样本，起脚处位于默认足心后方 50 mm。三列依次检查标称点、25 个候选、候选加离散摆腿检查。

| 足型 | 有效起脚样本 | 标称点合格 | 至少一个合格落点 | 至少一个落点且路径通过 |
|---|---:|---:|---:|---:|
| 前足 | 1,163 | 54.43% | 88.39% | 85.73% |
| 后轮 | 990 | 47.27% | 84.75% | 84.55% |

全部 2,457 个假设位置中，四足同时各有至少一个合格端点的比例只有 12.37%。该值包含起脚不合法的假设位置，也没有验证同一组落点的动力学可行性。这一实验只描述地图上是否存在候选，不能推断训练后的通关率。实际训练还需验证策略能否把机身带到有空隙的位置。

## 对应代码

- [选点、动作修正和辅助损失](../long_t1/placement.py)
- [足印与路径标签](../long_t1/isaac/placement_labels.py)
- [接触事件和误差](../long_t1/isaac/placement_tracking.py)
- [Manager 状态与观测边界](../long_t1/isaac/mdp/state.py)
- [PPO 训练](../long_t1/ppo.py) 和 [闭环评估](../long_t1/isaac/evaluate.py)
- [独立任务调度](../scripts/train_placements.py) 和 [几何检查](../scripts/placement_survey.py)
