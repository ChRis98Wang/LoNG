# T1-20261226-08 · 看过的玩具，后脚还能避开吗？

[效率对照与续训](Performance08.md) · [实验记录](ExperimentLog.md) · [最初七路](StagedTraining.md)

## 现在的训练决策

用户提供的 100 轮快照中，Clearance 与 Swing 已入 brake，到达 76.23% / 58.21%，站稳 0.10% / 0.06%。两路保留。Probability 的 walk 到达 47.69%，保留为概率基线。Direct、Task FMN、Risk 的到达分别为 29.37%、4.03%、8.32%，需要看同阶段趋势和每百万步的达标数。PFF15 到达 0.01%、失败 42.50%，优先看失败组成。窗口混有阶段切换，不能据此比较停车能力。这七路都还没有验证玩具避碰。每轮实际 10.9–11.9/12 次 PPO 更新，以前每轮一次更新的吞吐没有可比性。

以下命令使用本分支的审计脚本，参数指向各自日志目录。

```bash
python -m scripts.audit_toy --stage brake --recent-episodes 1024 "$CLEARANCE" "$SWING"
python -m scripts.audit_toy --stage walk --recent-episodes 1024 "$PFF15"
```

- 先看进入目标区、航向达标、达标后剩余时间和最长稳态保持的分布，再看速度、偏航、位置或失败打断的次数。速度 <0.15 m/s、偏航角速度绝对值 <0.30 rad/s，位置和航向合格并持续 100 个控制周期。估计目标仍触发步态时需查里程计漂移。暂不放宽验收。
- 默认阶段晋级看连续两个各 512 局的窗口。walk 到达且不失败至少 75%，失败至多 10%。brake、full 的站稳与合格率均需至少 85%。审计脚本取最近结算的同阶段回合，滚动切块可能不与晋级计数对齐。
- PFF15 在空场屏蔽了几何监督，但旧版随机场仍可能给出非零指令。新建模型把 250 个 logit 的权重和偏置置零，初始概率 0.5 超过 0.35 拒选线，因此初始指令置信为零。首批有效几何样本仍可训练三组输出。恢复旧模型会还原其原权重。尚未证明这是失败的主因。如两窗仍大量失败，保留检查点，另开新目录测试中性初始化。该修改只针对新建 PFF15。

## 三个条件

| 控制模式 | 执行 | 记忆 | 问题 |
|---|---|---|---|
| free | 每拍重选，原控制器 | SRU | 原版基线 |
| locked | 每次摆动固定目标或拒选，闭环修正 | SRU + 每足 5 个显式状态值 | 锁点和执行修正合起来有无收益 |
| spatial | 同一锁点控制器 | 再加 4 m × 4 m 局部缓存和共享局部卷积 | 离开视野后，后足的覆盖和命中能否同时提高 |

只为 probability 与 clearance 提供后两项。三种条件均无 FMN token bank 或 Transformer。PFF15 仍保留 FMN 式令牌记忆，属于另一条对照线。空间缓存放在主机侧张量预处理，Actor 只接收当前对齐的观测。既有锁点的 20 个数放在第三行状态前端，随 SRU 每拍回传。只能用估计位姿、主 ToF 和本体，不读取仿真真值。

```mermaid
flowchart TD
    tof["主 ToF 288×190 · 10 Hz"] --> grid["曝光时的高度与观测掩码"]
    prop["47 维本体"] --> odo["腿式里程计"]
    odo --> cache["80×80 高度缓存 · 5 cm"]
    grid --> cache
    cache --> crop["当前机身 2×40×30"]
    grid --> crop
    crop --> cnn["CNN → 256"]
    cnn --> sru["SRU 512 · 50 Hz"]
    prop --> sru
    cmd["目标 5 · 相位 8 · 时序 2"] --> sru
    sru --> base["关节均值 12"]
    sru --> pred["4 足 × 25 个分数"]
    cache --> local["按足查询 5×5 · 共享卷积 2→8→1"]
    local --> pred
    pred --> target["相位预锁或拒选"]
    odo --> target
    target --> servo["锁点重投影与足端误差修正"]
    prop --> servo
    base --> servo
    servo --> out["限幅 · 关节目标 · PD"]
```

### 记忆与标签

每个曝光只写一次。缓存使用估计曝光位姿、离散地址标签、高度和时间戳。过期 6 s，置信度随时间线性下降。有效新观测可覆盖旧障碍。传感器超龄 0.30 s 抑制回忆。缓存不能记住从未看见的物体。5 cm 单元无法单靠栅格保证 2 cm 命中，需同时测里程计漂移和观测龄。

当前地图编码为 256 维，与本体及指令合为 318 维。E 预测几何相交，F 预测截断净距。4 足共享的局部卷积只增加 161 个训练参数。候选点间隔 3 cm，横纵各 ±6 cm。模拟器标签监督全部候选，空场关闭几何损失。记忆支持度只表示证据时效。几何相交概率也不能当作真实碰撞发生率，仍需按脚和遮挡时长对真实碰撞校准。

### 锁点与梯度

相位达到 0.55 时预锁，跨越周期后在 0.15 之前保持。未知候选禁止选取，拒选也保持到本摆动结束。静止与复位清除锁。每拍将固定点变换回当前机身，输入前馈误差和实测误差。前者用策略关节目标的正运动学，后者用本体实测关节角。两项逐轴截到 ±8 cm，后者乘 0.30。阻尼逆雅可比加可学习修正，经 tanh 限幅到 ±0.50 归一化动作，再乘相位门和置信度。该限幅约束单项修正，总动作沿用原安全限幅。

硬选点不反传。PPO 复用采样时每拍保存的锁点，镜像支路使用对应反射目标。策略梯度经均值、执行修正、SRU 与视觉编码器传播，局部评分由有标签时的辅助损失训练。终止行独立清零。Critic 的真值地形和干净姿态不会进入 Actor。单独检查后脚的有效选点覆盖、有效选点的 2 cm 命中、每次移动落地的无碰命中和拒选占比，避免靠少选提高命中率。

## 启动与验证

换控制模式必须从新目录起训。优先比较同一个 clearance 头的 locked 与 spatial，单卡可顺序跑。已训练的 free 策略只做历史参考。可用卡明确后设置 GPU。

```bash
CUDA_VISIBLE_DEVICES="$GPU" LONG_PROFILE_EVERY=10 python -m long_t1.isaac.toy_train \
  --foothold-method clearance --foothold-control spatial --start-stage walk \
  --num-envs 512 --steps 64 --epochs 3 --minibatches 4 --lr 2e-5 \
  --iterations 50000 --out runs/lock08/clearance-spatial

python scripts/train_placements.py --lock-matrix --gpus 0,1,2,3,4,5 \
  --envs 512 --steps 64 --minibatches 4 --iterations 50000 --out runs/lock08 --dry-run
python -m scripts.probe_lock_response --feedback-only
python -m scripts.probe_lock_response
python -m scripts.export_actor --checkpoint runs/lock08/clearance-spatial/latest.pt --output actor.onnx
```

矩阵预览只打印命令。导出固定 batch=1，FP32，opset 18，单文件必须严格小于 15,000,000 字节。输入 `grid, proprio, goal, phase, timing, sru`。locked 额外输入 `odom_pose`，spatial 再加 `foothold_map`。每拍回传 `next_sru`。相机处理、外部缓存、限位、PD 不在图内。零相位时使用安全 atan2。PFF15 保持原来的独立导出入口。发布前必须用真实检查点、实际推理后端和部署预处理复验。
