# T1 Precision · FMN 里程计复核

对应实验 **FMN-LT-01**，基线 LoNG `19616aa`。唯一参考是 [amazon-far/forget-me-not 的 stones 配置](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/configs/stones/fgn.yaml#L137-L165)。作者源码、LoNG 自有模块、训练效果分别验收。当前没有新版收敛结果。

## 对齐边界

| 部分 | 实现依据 | 可检查行为 |
|---|---|---|
| 观测 | [作者 actor_obs](https://github.com/amazon-far/forget-me-not/blob/b67573a/configs/stones/fgn.yaml#L842) 与 [T1 映射](../long_t1/odom_runtime.py) | 机身角速度 3、投影重力 3、关节偏离初始角 12 乘 3、两拍角差除以 0.04 s 后乘 0.3、上拍限幅前动作 12、左右相位 sin/cos 4、零等待编码 −1。整体限幅 ±10。64 个相机列置零，输入宽 111。 |
| 镜像与输出 | [作者 GRU](https://github.com/amazon-far/forget-me-not/blob/b67573a/forget_me_not/algorithms/ppo/jax_memory_backbones/odometer.py) 与 [本地实现](../long_t1/fmn_odom.py) | Linear 256、LayerNorm、ELU、单层 GRU 256、Linear 6。两路共享参数，分别保存隐状态。按输出轴限幅 0.1 m、0.1 m、0.4 rad，映回后平均。起点静止，参考三列恒零。共 424,966 个参数。 |
| LT 监督 | [作者损失](https://github.com/amazon-far/forget-me-not/blob/b67573a/forget_me_not/algorithms/ppo/odometer.py) 与 [作者 PPO](https://github.com/amazon-far/forget-me-not/blob/b67573a/forget_me_not/algorithms/ppo/jax_ppo.py#L967-L981) | 机器人局部增量左逆作用于机体系下的起点位姿。累计项比较 x、y、cos ψ、sin ψ，单步项的六列误差各除以 0.01 再取均方。总损失为 10 倍累计项加单步项。标签使用扭转偏航。 |
| 时间 | [监督器](../long_t1/fmn_supervision.py) | 重置时只让清零的行读取 t0。t0 无前驱位移，t1 第一段有效。收集动作前观测，终止后换入新 t0，不跨局。512 拍整段回放，边界保留脱图隐状态、以真值重锚损失。重置切断对应行，不因普通触地截断。 |
| 优化 | [上游配置](https://github.com/amazon-far/forget-me-not/blob/b67573a/configs/stones/fgn.yaml#L277-L331) | 独立参数的 Adam，梯度范数上限 3。4 遍 × 32 批，按完整环境序列打乱。学习率按 6000×128 次更新从 4e−4 余弦降到 1e−5。少于 32 个训练环境时按环境数减少批数。 |
| 使用 | [里程计](../long_t1/odometry.py) 与 [训练器](../long_t1/train.py) | 零增益只观察。增益 1 时完整替换平面 Δx、Δy、Δψ，禁止混合增益。控制器仍用解析速度、倾角和高度。PPO、地图、落足头不会反传至 GRU。 |

**适配范围**　T1 的 12 个执行关节、传感器噪声和连续 1.65 Hz 步态时钟来自本项目。LoNG 使用 64 拍 PPO、每 8 段合并一次里程计监督、末 1/8 环境只做里程计验证，默认 608 或 544 环境。原任务使用另一机型、8192 环境和不同的混合精度配置。此处对齐的是作者的 side odometer。LoNG 的 SRU、双价值、头部 ToF 空间缓存、单动作头、奖励和课程都是本项目设计。没有移植作者的 Transformer、token 记忆库或整套 PPO。保留旧 GRU 类仅用于历史模型读回。不能从旧 V20 权重开始这项实验。

## 复核方式

在独立 CPU 环境安装本项目测试依赖和 `jax[cpu]==0.6.2`。脚本先核验作者源码内容再运行。

```bash
git clone https://github.com/amazon-far/forget-me-not.git ../forget-me-not
git -C ../forget-me-not checkout b67573abc67d362c0c9d98946bd89760e75906ff
python -m scripts.verify_fmn_oracle --upstream ../forget-me-not
python -m pytest -q tests/test_fmn_*.py tests/test_park_reward.py tests/test_precision_course20.py
```

比较同权 CPU FP32 合成序列，含镜像、跨段状态、连续重置。前向、LT 损失、全部参数梯度分别核对。该测试不能替代传感器校准、学习曲线或未见场景闭环评估。移植依据作者 Apache-2.0 代码，保留[原许可证](licenses/forget-me-not-LICENSE.txt)。本仓库改写为 PyTorch，增加 T1 映射、分段批量回放、留出统计和 LoNG 接口。

## Park 首阶段

**T1-20261228-BRAKE4** 更新短停与全程停车。下方 WALK 是原始对照。新控制器使用相同的目标编码，时钟平移请求按 `sqrt(clip((d−0.14)/0.26, 0, 1))` 降至零。航向单独给出上限 0.35 的修正请求，取二者较大者。控制只用估计目标，停车奖励在真值坐标使用同一平移曲线。保留 Walk 的直行奖励。停车的连续保持势函数变为 `3u(1.5−0.5u)`，其中 `u=H/100`。按原导航折扣计算势差。详见[实验与测量口径](ExperimentLog.md#park-brake4)。

可选的 `--park-fmn` 只在完整监督段间切换增量来源。此项实验的留出门槛和切换逻辑属于 T1 训练课程。FMN 模块、优化器、损失、初始隐藏状态的截断和段内反传保持原实现。更新后由完整环境重置重新开始，保留训练进度。对照脚本的 gain 1 从评估首帧生效，独立于训练门槛。

实验 **T1-20261228-WALK** 在 FMN-LT-01 之上只调整 LoNG 的 Park 训练和观测指标。保留 FMN 原有监督、梯度截断、影子模式、稳定奖励、相位时钟、控制滤波及严格停稳标准。见[课程](../long_t1/isaac/park_course.py)、[课程测试](../tests/test_park_course.py)与[奖励测试](../tests/test_park_reward.py)。

- 初始高斯标准差从 0.23 降至 0.16，仍由 PPO 学习。仅在新建 Park 时改变初始化，12 维采样与对数似然的计算方式不变。
- 直行训练 5 s，参考点 X=1.8 m，巡航目标 0.25 m/s。按标称速度走 1.25 m 后离参考点仍有 0.55 m，通常不触发 0.40 m 减速区。估计位姿用于控制，真实位姿只用于奖励、监督和评估。
- 直行导航塑形按秒计算。记 p 为每秒目标剩余距离的减少量，正向封顶 0.25 m/s，失败拍不发正分。v 为平面速度误差的平方，l 为相对目标连线的垂距，h 为按当前速度目标归一化的航向误差。直行项为 `4p − 0.65v/(0.16²+v) − 0.35 min((l/0.15)²,2) − 0.30 min(h²,2)`。距离下限按停车内圈 0.098 m 截断。退一步后向前恢复也能获得反馈，闭合往返的未折扣位移净收益不大于零。关闭保持奖励和额外到站奖金，保留路线边界、动作平滑、非足触地等原有约束。
- 达标标准为结束时沿指令方向净前进 ≥0.65 m、绝对侧偏 ≤0.15 m、航向误差绝对值 ≤0.20 rad，未失败且走满 5 s 或提前成功。稳定前进率 ≥70% 且失败率 ≤10% 后切入短距停车。每个条件须连续两窗通过，每窗至少 512 局。

- 短停与全程恢复原停车塑形。在 0.40 m 外目标速度 0.25 m/s，进入减速区后按剩余距离的平方根下降，0.098 m 时为零。以目标方向、横向误差和航向误差调制前进收益。只奖励刷新本局最佳距离的部分，正向计分速度封顶 0.25 m/s，后退扣分。
- 以连续停稳拍数 H 构造势函数 3H/100，按导航折扣 0.997 计算势差。中断、失败、未完成超时会撤销局部保持收益。成功另给一次 1 分。速率项按 0.02 s 积分一次。该结论限于此项折扣奖励，不代表 PPO 的超时引导值为零。
- 短停采样 X 在 0.65–1.65 m，限时 14 s。连续两窗停车成功 ≥60% 且失败 ≤10% 才进入全程。之后仅按 X=3.27 m 的完整回合验收，位置误差 ≤0.14 m，航向误差 ≤0.10 rad，速度 <0.15 m/s，机身 z 角速度绝对值 <0.30 rad/s，连续 100 拍。两窗各至少 512 局，站稳率均 ≥80%。Park 不接管 GRU，不测避障。
- Place 不复用旧验证值。至少 4096 个当窗有效两秒片段，误差比 ≤0.80，另验收实际落足和停车。以更新后的留出误差打分。切换到 Geometry 前应对同一存档额外比较增益 0 与 1，记录航向、终点误差和停车。这个配对评估属于建议，尚未设为自动门槛。

## 风险和复查顺序

先确认新版 Park 的到达、连续停稳、跑偏和倒地，再核对 Place 同脚同次触地与后脚覆盖。Geometry 与 Predict 冻结控制器分开学几何、实际事件和时窗冲击。概率场只对执行过的落点有结果，拒选、未知不能当安全负例。非地面法向力残差也不能单独确定碰撞对象。Field 先比较 Target、Risk、Map-Lead、Full。四组都带事件排序，另做同存档关闭排序的评估。

Full 前向所需网络含独立里程计共 3,937,992 个参数，仅 FP32 参数即 15,751,968 字节。若交付要求是十进制 15 MB 的一体包，当前这组参数已超预算。Actor 导出与完整部署包分开测量，尚无新版一体 ONNX 验收。
