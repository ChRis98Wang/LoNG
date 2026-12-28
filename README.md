# LoNG · T1 Precision V20

这一分支只推荐一条无教师训练路线。先证明 T1 能走到目标、连续停稳，再证明每条腿能执行指定偏移，最后才把选择落点交给空间记忆和实测碰撞概率场。每个阶段只训练一次，共用同一条权重传递链。控制频率 50 Hz，Newton MJWarp 物理 400 Hz，Isaac Lab 3.1 Manager 环境。

[实验记录与 K 路线取舍](docs/ExperimentLog.md#precision20) · [训练入口](long_t1/isaac/precision_train.py) · [达标规则](long_t1/isaac/precision_course.py) · [停车与指令](long_t1/isaac/precision_control.py) · [触地配对](long_t1/isaac/placement_tracking.py)

## 从零开始

在已有 Isaac Lab 3.1、Newton 1.9、MJWarp 4.1 和 PyTorch 的 Python 3.12 环境中运行。下面以物理 GPU 2 为例，先确认该卡可用。四阶段依次使用同一块卡。

```bash
git clone --single-branch -b feat/precision-first-v20 https://github.com/ChRis98Wang/LoNG.git LoNG-v20
cd LoNG-v20
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/precision20 --stage park --through field \
  --device cuda:0 --iterations 50000 --seed 2026 --layout-seed 2026
```

只想先跑到指定落足，把 `--through field` 换成 `--through place`。省去 `--through` 就只跑指定的一个阶段。单独启动后半段时，必须已经有本次正式训练产生的 `runs/precision20/place/passed.pt`。

```bash
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/precision20 --stage memory --through field --device cuda:0
```

- 每阶段最多 50,000 轮。前三阶段达标就保存 `passed.pt`、释放进程并进入下一阶段。达到轮数上限仍未通过时保留 `latest.pt`，串行命令停止。最后的 field 达标后继续训练至上限。
- 新阶段只迁移匹配的模型和里程计权重，保留相机随机化进度，重新创建优化器、统计窗口、模拟器和隐藏状态。默认不续训，拒绝非空目录、错误前序、旧版和短测存档。更换机器可用 `--source /path/to/previous/passed.pt`。
- 默认空场 608 环境，玩具阶段 544 环境，按旧版整卡占用估算接近 20 GiB。显存随驱动、布局和并发变化。用 `--num-envs 512` 可统一降低并行度。每轮 64 步，3 遍 × 4 批，初始学习率 2e-5。
- 下列短测只检查启动、更新和跨阶段传权。短测使用独立目录，绝不生成正式放行存档。两轮只有 2.56 秒仿真时间，不能用于估计任务成功率。

```bash
CUDA_VISIBLE_DEVICES=2 python -u -m long_t1.isaac.precision_train \
  --root runs/check20 --stage park --through field --smoke \
  --num-envs 8 --iterations 2 --minibatches 1 --device cuda:0
```

## 每个阶段学什么

| 阶段 | 训练任务 | 每个验收窗口的最低要求 |
|---|---|---|
| park | 空场前 1,000 轮采样 0.85–1.85 m 短程，之后目标 X 为 3.27 m。禁用新锁点和落足修正。 | 只统计完整距离，站稳率 ≥80% |
| place | 空场全程。每只脚从中心外的八个近邻中随机取一个指令，坐标轴间隔 3 cm，每次摆动只认一个目标。 | 站稳 ≥80%，已选点 2 cm 命中 ≥70%，选点覆盖 ≥90%，后脚干净命中占全部后脚运动触地 ≥60%。2 s 留出误差比 ≤0.80，至少 4,096 条有效区间 |
| memory | GRU 修正本体里程计，重投影头部 ToF 观测到 6 s 局部缓存。四脚各查询 5×5 候选，以落点间隙和整腿扫掠风险筛选。 | 只统计玩具回合。实际站稳 ≥50%，零碰成功 ≥30%，覆盖 ≥40%，后脚干净命中 ≥20%，后脚有记忆证据的比例 ≥50% |
| field | 保留几何筛选。仅用真实执行的落足及对应整腿接触学习概率，按同脚同候选历史样本数调节排序力度。 | memory 同款门槛，每窗另需至少 32 个正例、32 个负例。仍需留出布局上的独立对照 |

每窗累计至少 512 个符合场景条件的结算回合，含失败和超时，按采样批次边界关窗，连续两窗通过。除 park 外各窗还须至少 512 次选点配对、512 次后脚运动触地。短程切换前已开始的短程回合永不计入 park 验收。门槛是本次研究的训练准入条件，未在实机验证。

物理终止保持严格。目标距离 ≤14 cm、航向误差 ≤0.10 rad、线速度 <0.15 m/s、偏航角速度绝对值 <0.30 rad/s 连续 100 个控制步。到达率单列，玩具成功还要求无碰撞。擦碰后仍完成 2 s 停稳的回合只计站稳，不计零碰成功。计时和触地判定使用仿真测量，Actor 只使用传感器和任务指令。没有教师权重、动作模仿或仿真真值导航输入。

## 时钟与落足

- 四脚时钟频率 1.65 Hz，占空比 0.60，前左与后右同相。支撑误差、抬脚净空和对角支撑奖励沿用原实现。前两阶段 GRU 只训练自己的监督损失，修正增益为 0。后两阶段固定为 0.25，不再依赖玩具到达率触发接管。
- 估计距离进入 40 cm 内停止发新指令，已锁定的摆腿仍可完成。停车采用位置和航向双阈值，进入时取成功容差的 70%，退出时取 95%。相位活动度衰减到零，支撑目标回到四脚着地。PD 残差低通作用在动作采样之后。
- 触地以首次加载点为准，后一个控制步确认。干净且距指定点 ≤2 cm 的落脚再按实际触地相位计算时序代价，离预期加载时刻越近，扣分越少。最优代价为零，避免原地刷步。2 cm 命中率仍然只由空间误差决定。
- 玩具从 L0 四个开始，随机形状、位置和布局偏移。每个玩具阶段按 10%、20%、50%、70%、85% 逐步分配玩具环境，其余复习空场。玩具数量按独立课程升降，最高 96 个。

## 监控、回放和独立评估

```bash
python scripts/monitor_long.py --root runs/precision20 --port 16010
```

打开 [本机看板](http://127.0.0.1:16010/)。看 Precision 阶段、连续通过窗数、有效触地覆盖、后脚干净命中和 2 s 留出误差。只复制文本或表格。已选落点指标是 `selected_hit_rate_2cm`，几何中心参考的 `placement_hit_rate_2cm` 不能替代它。

```bash
CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.play --backend isaaclab \
  --device cuda:0 --checkpoint runs/precision20/place/passed.pt --scene toy_empty_full

CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.evaluate \
  --checkpoint runs/precision20/place/passed.pt --device cuda:0 \
  --scene toy_empty_full --episodes 128 --seed 3029 --dr-mode full
```

比较同一个 field 存档在同一批未训练布局上启用和禁用经验概率排序的结果。报告零碰站稳率、后脚干净命中、玩具碰撞和到达率。确认禁用排序对照仅改变经验概率的作用。

```bash
eval_precision_field() {
  CUDA_VISIBLE_DEVICES=2 python -m long_t1.isaac.evaluate \
    --device cuda:0 --checkpoint runs/precision20/field/passed.pt \
    --scene toy_l0_4 --episodes 128 --seed 3029 --layout-seed 7429 \
    --random-shapes --dr-mode full "$@"
}
eval_precision_field
eval_precision_field --disable-event-ranking
```

V20 使用 Isaac Lab 管理器中的停车控制、动作滤波和相位状态。原有 MuJoCo 回放无法复现这一控制链。部署须在 Actor 外同步实现控制器、里程计、深度处理、缓存与状态复位。禁止仅凭离线 Actor 输出判定可以上机。

## 头部主 ToF

仅启用 `BASELINK/tof_main`，原生深度帧为 **288×190**（宽×高），10 Hz。在当前模型中，光心相对机身原点前移 286 mm、左右居中、下移 14 mm，向正前方下俯 7.5°。水平站立时，最近一排像素约在机身原点前 0.810 m 看到地面。前足正下方需要依赖历史信息。图示采用仿真参数，实机外参与视场仍需标定。

![主 ToF 的侧视、俯视与平地盲区](docs/figures/tof_main.svg)

[查看六个场景的原生深度帧](docs/figures/T1_tof_depth.png) · [相机定义](long_t1/isaac/camera.py) · [场景配置](long_t1/isaac/t1_env_cfg.py) · [Manager 任务项](long_t1/isaac/mdp)

## 历史方法

训练入口已收敛到上述四个阶段。Direct、独立 Swing、旧 Risk、PFF15 和旧六路并跑不进入 V20 训练或验收。保留[旧版复现实验说明](https://github.com/ChRis98Wang/LoNG/blob/c8a6450feec533c8b7029c5accc21a1001b9b6f2/README.md)与已有检查点读取能力。
