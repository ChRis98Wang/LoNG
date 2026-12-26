# T1 玩具任务诊断

本次增加测量，不改 PPO 的拒绝条件、动作、奖励、课程或终止阈值。已经启动的训练进程不会自动加载新代码。旧的回合汇总无法还原未曾记录的逐拍数据。

## 一、先看旧日志，再做等样本比较

在仓库根目录运行。只读标准训练日志，结果直接打印到终端。可传多个训练目录。`--end` 固定末轮，默认取各路最近的完整窗口。中间有跳轮、重复、回合计数不符、样本数不能由完整轮次组成时应先分开处理日志。

```bash
python scripts/audit_toy.py --samples 8192000 runs/placements/{probability,clearance,swing,direct}
```

256 环境 × 64 拍取 500 轮，512 环境 × 64 拍取 250 轮。两者均为 8,192,000 个采样步。结算按结束轮次，可能跨越窗口边缘。不同检查点训练的累计样本数、随机种子、场景和学习率仍需对齐。总吞吐用样本总数除以采样与更新总秒数，采纳样本数包含多遍使用。

## 二、复测检查点

下面生成新评估样本，无法复原原训练的随机轨迹。在对应分支和 Isaac Lab 环境下使用空闲 GPU，将 CKPT 指向兼容检查点。请让场景种子与待排查的运行一致。每个环境只结算第一局。评估使用确定性动作，训练时还会采样。

```bash
export CKPT=/path/to/latest.pt
export LONG_TRACE_ENVS=2
out=$(mktemp -d)
python -m long_t1.isaac.evaluate --checkpoint "$CKPT" --scene toy_l0_4 \
  --episodes 128 --layout-seed 2026 --seed 3029 --dr-mode checkpoint --output "$out/check.json"
python scripts/audit_toy.py "$out/check.json"
```

同样设置下用 `--dr-mode clean` 另测一轮可检查随机扰动的影响。脚本检查评估初始目标和结算目标是否一致，并从车道坐标重算最近点、首次到达与首次航向达标时的距离。训练日志没有独立的初始目标，只能检查结算目标和记录的几何量。

## 三、回合记录

- `distance_m` 是终局平面距离。`min_distance_m` 与 `closest` 是执行动作后各控制拍中的最小值与对应快照。`first_entry` 与 `first_capture` 缺失时为 null。目标在车道坐标中，单位为米、弧度。`actor_pre_*`、`moving` 来自执行该拍动作前，位置和里程计误差来自该拍完成后。
- `remaining_s` 不含当前拍。如果本拍已经满足全部条件，2 秒所需的 100 拍里已有 1 拍，还要 1.98 秒。`longest_hold_s` 是每局最长连续满足时间。`blocked_ticks_after_entry` 从首次有效到达拍开始计数，`hold_break_causes` 仅在已累计正时长后中断才计数，原因可重叠。超时结束时尚在计时不算中断。`eligible` 影响奖励和最终合格判定，不直接参与计时。
- `failure_causes` 可同时包含非足端接触、过度倾斜、低机身、世界边界、侧向出界、配置开启的玩具触碰终止和站稳后碰撞不合格。`net_peak_n`、`floor_peak_n` 和 `residual_peak_n` 取自相同物理历史。先按子步和连杆做向量相减再取残差峰值，不能直接相减两个峰值。`toy_over_threshold_ticks` 是超阈值的控制拍数，和去抖事件数不同。`min_foot_toy_gap_m` 是采样时刻的几何近似，不能替代力传感器。
- `approx_kl` 只统计采纳批。`stop_kl` 为触发早停的被拒批次，`stop_exact_kl` 为未裁剪对角高斯的 KL(old || new)，`stop_kl_top_share` 是最大单样本占非负估计总量的比例。没有被拒批时不填零。旧日志可能不含这些字段。

## 四、四种落足头的抽样

默认对编号 0、1 的环境记录所有完成的摆动。`LONG_TRACE_ENVS=0` 关闭落足明细，`LONG_TRACE_ENVS=N` 采集前 N 个环境。完整记录会增大日志与诊断开销。每足每回合保留前 300 条，额外事件计入 `trace_overflow`。抽样环境不代表所有环境。

`placement_trace` 以所在回合、环境、足名和摆动序号配对。`prediction_tick` 是离地前的动作输入拍，`release_tick` 是首次卸载拍，`impact_tick` 是随后经确认的第一次触地拍。首次触地坐标冻结在确认前。`at_release` 和 `before_impact` 同时给出该动作对应的候选点、置信门、相位权重、三关节目标与 FK。所有 XY 均在同一车道坐标系。原有 `placement_error_sum_m` 的参考点来自卸载拍仿真几何。`candidate_error_m` 使用卸载前策略选点，仅在置信门开启时提供。相位权重为零时偏移没有施加到动作上。`candidate_shift_m` 含机身平移和转动，应结合网格索引解释。

控制器下发的是经过延迟、偏置、限幅后的关节角目标，未下发固定 XY 命令。`commanded_fk_xy_m` 用动作前真实基座姿态对目标关节角做正运动学，仅用于诊断。`actual_xy_m` 表示足球或轮心的水平投影。`direct` 输出连续偏移，不存在离散索引。网格方法拒绝所有候选时不记录伪选点。
