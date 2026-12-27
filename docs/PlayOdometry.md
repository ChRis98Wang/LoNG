# T1-20261227-10 · MuJoCo 与 Isaac Lab 双后端

[独立技术报告，下载 HTML 后用浏览器打开](LoNG_T1_Play_Report.html)

从仓库根目录运行，CK 指向固定的 T1 toy 检查点。MuJoCo 路径可以单独在 CPU 机器上运行，无需安装 Isaac Lab。

```bash
python -m pip install -e '.[play]'
export CK=/path/to/latest.pt

# MuJoCo 原生三维窗口，另一个窗口显示 ToF、UWB、Actor 地图和预测
python -m long_t1.isaac.play --backend mujoco --checkpoint "$CK" --scene toy_l0_4 --uwb sim

# Linux 无桌面，需 EGL 和带 libx264 的 ffmpeg
MUJOCO_GL=egl python -m long_t1.isaac.play --backend mujoco --checkpoint "$CK" --scene toy_l0_4 --uwb sim --no-window --video mj-play.mp4

# 训练端同源的 Isaac Lab Manager
python -m long_t1.isaac.play --backend isaaclab --checkpoint "$CK" --scene toy_l0_4 --uwb sim
```

MuJoCo 内使用 T1 XML，自由基座、12 个位置伺服和两个被动后轮。按检查点物理频率步进，要求为 200 Hz 整数倍。四次插值构成一个 50 Hz 控制步。策略读本体和按头部标定计算的 288×190 光轴深度，几何射线只与地面和固定玩具盒求交，三维展示相机不进入策略。使用原生窗口时可转动视角，Q 退出和空格暂停在传感器窗口操作。Linux 无桌面只录制时不需要 OpenCV 窗口。

该后端使用 clean 模式，复用布局生成器但单独抽取目标，随机数流与 Isaac Lab 不同。跌倒诊断采用基座高度小于 0.16 m 或机体上轴与世界上轴内积小于 0.45，也可到达场景时间上限。终端打印时长、结束原因及终点距离。正式奖励、到达和连续站稳统计仍请用 Isaac Lab evaluate。以下第 1 节介绍默认 Isaac Lab 模式。

# T1-20261227-09 · 从回放判断里程计能否接管

基于 [Clearance Spatial / Locked](https://github.com/ChRis98Wang/LoNG/commit/d88c21fa2cba2aab5d430e8df48ead8a6129e6bf)。沿用 Isaac Lab Manager、Newton MJWarp 和原策略。建议先在同一轨迹上看 0.5–2 秒相对位姿漂移，再看单独改变里程计后，后足误差和导航成功率怎样变化。UWB 另做对照，避免它把局部漂移遮住。

## 1　启动回放

在现有 Isaac Lab 3.1 训练环境中执行。用独立 worktree 可以保持在跑目录的源文件原样。将下文的 `RISK_CK` 和 `SPATIAL_CK` 设成两份已保存检查点的绝对路径。优先用已归档的固定轮次，避免两次比较期间 latest.pt 更新。

```bash
git fetch origin feat/long-spatial-gru-odometry
git worktree add --detach ../LoNG-09 origin/feat/long-spatial-gru-odometry
cd ../LoNG-09
python -m pip install 'Pillow>=10.1'
export RISK_CK=/path/to/long-risk/latest.pt
export SPATIAL_CK=/path/to/clearance-spatial/latest.pt

# 无桌面服务器。需要 ffmpeg 和 libx264，输出路径必须不存在
python -m long_t1.isaac.play --checkpoint "$RISK_CK" \
  --scene toy_l0_4 --uwb sim --no-window --video risk-4.mp4

# 有桌面且已装带 GUI 的 OpenCV。空格暂停，Q 或 Esc 退出
python -m long_t1.isaac.play --checkpoint "$SPATIAL_CK" --uwb sim
```

不指定场景时使用检查点所处课程，无法解析时会要求显式指定。支持 `--dr-mode clean|checkpoint|full`，默认 checkpoint。默认 50 Hz 控制、25 fps 输出，可设 `--fps 10` 降低绘制开销。`--speed` 只影响窗口播放速度。离线视频保留仿真时间。每回合结束打印可复制 JSON，含原因、用时、到达、站稳、碰撞以及局部里程计终点误差。面板只挂接在 play 入口。

| 面板 | 如何读 |
|---|---|
| Head ToF | 头部唯一的 tof_main，288×190，10 Hz，沿光轴 Z。展示本次决策已收到的经扰动深度及曝光时间、帧龄。等待和过期时留空。 |
| Odometry & UWB | 青色轨迹是导航估计，蓝色标出对齐后的定位点，黄色是目标。显示米制 XY、来源、有效性和帧龄。底栏距离从本拍 Actor 的目标向量还原。 |
| Actor height grid | 实际输入的 40×30 双通道栅格，格长 5 cm。Spatial 的支持度包括历史记忆，可能在当前 ToF 中已看不到。 |
| Model prediction | 与本拍动作共用一次前向。主干和循环状态只推进一次。具体语义见下表。 |
| Body motion / Nearby toys | 用仿真刚体位姿和场景几何绘制的斜视、俯视和四足中心高度，仅用于核对执行。没有额外相机输入。 |

| 检查点 | 热图语义 |
|---|---|
| LoNG Risk · occupancy-v2 | 27×20 点占用预测，sigmoid 后显示。格子峰值无法直接当作下一步触碰概率。旧版池化模型需按旧标签解释。 |
| Probability | 每足 5×5 候选的落地几何风险 |
| Clearance、Locked、Spatial | Clearance 输出带符号净距，单位 cm。Probability 变体仍显示风险。Spatial 无支持的格子留空。锁点跨拍保持，当前候选不代表实际锁点。 |
| Swing / PFF15 | 落地、摆动各分量的最大值，PFF15 后轮还包含滚动分量。最大值不等于联合事件概率。 |
| Direct 或关闭预测头 | 显示无输出 |

空场阶段关闭几何监督。把空场权重切到 4 个玩具可查传感器、几何和连线，不能据此证明避障。历史几何训练未知时显示 unknown。要验证概率，使用有玩具、正格非零的留出布局，分开报告正负格、Brier、可靠性曲线和实际碰撞。

## 2　接已定位的 UWB x、y

`--uwb off` 为默认。`--uwb sim` 在仿真位置上另加 10 Hz 采样、默认 3 cm 标准差和 100 ms 延迟，专门用于测试定位链路。外部数据已是米制机体参考点坐标。上游先做标签安装偏移补偿，时间从同一次回合起点算起。XY 不提供航向。仅有一条无关的实测轨迹时保持只读，日志和仿真不对应会产生错误修正。

```csv
t_s,x_m,y_m,quality
0.00,12.000,8.000,1
0.10,12.005,8.027,0.95
0.20,12.010,8.053,0.90
```

```bash
# CSV 带表头，quality 列可省略。起点坐标 12,8 米，初始机头沿 UWB 的 +Y
python -m long_t1.isaac.play --checkpoint "$RISK_CK" \
  --uwb csv --uwb-csv uwb.csv --uwb-origin 12 8 --uwb-yaw-deg 90 \
  --uwb-gain 0 --no-window --video uwb-monitor.mp4

# Linux 实时管道不带表头，每行 t_s,x_m,y_m[,quality]，在回合启动时同步时钟
your_uwb_reader | python -m long_t1.isaac.play --checkpoint "$RISK_CK" \
  --uwb stream --uwb-origin 12 8 --uwb-yaw-deg 90 --uwb-gain 0

# 先在相同仿真条件下只改增益，复查输入和站稳
python -m long_t1.isaac.play --checkpoint "$RISK_CK" --scene toy_l0_4 \
  --uwb sim --uwb-gain 0.10 --no-window --video risk-4-fused.mp4
```

外部源每次一局。实时管道不允许暂停或变速。读取端是文本接口，设备协议和时钟同步由上游提供。CSV 按测量时间投递，仿真延迟参数只对 sim 生效。坐标转换为 `R(-yaw₀) · (xy - origin)`，起点机头为 +X，左为 +Y。对照曝光时刻的估计，过滤低质量、过期、重复、乱序、无历史及大残差。默认质量下限 0.5、最大帧龄 0.35 s、拒绝距离 0.75 m，单次最多修正 3 cm。

增益为 0 时保持原来的 5 维目标输入。增益为正时，只累加导航平移偏置并重算目标。失联保持已有偏置，局部位姿继续积分。UWB 不改 yaw、足端锁点、局部栅格或 GRU 隐状态。回合重置清空偏置。终端 `odom_error_m` 仍统计局部位姿，和面板上经 UWB 修正的导航估计可以不同。play 不下发真机控制命令。

## 3　GRU 做什么

每 20 ms 用一份本体观测计算解析位移，再估计其残差。沿用 50 Hz 相位时钟、SRU 策略和原有空间栅格。新增模块只负责运动估计。没有把 FMN 的记忆库或 Transformer 加回 Spatial。

| 路径 | 输入与输出 |
|---|---|
| 44 维本体 | 角速度 3、投影重力 3、关节相对位置 12、缩放关节速度 12、缩放轮速 2、上拍动作 12 |
| 7 维补充量 | 4 个相位支撑权重、上拍航向系的解析 Δx、Δy、Δyaw |
| 86,403 参数 | 51 → Linear 64 → LayerNorm → ELU → GRUCell 128 → Linear 64 → ELU → Linear 3 → tanh。最后一层从零开始。每拍残差上限为 2 cm、2 cm、0.04 rad。 |
| 融合 | 解析增量加上增益乘残差，在旧航向系积分。XY、yaw 供栅格、锁点和目标使用。保留原解析速度输入。 |
| 监督 | 每拍在自动复位之前记录仿真局部相对运动。分别按预测和真值航向积累 SE(2) 位姿，在 1、5、25、50、100 拍上计算 Smooth L1。跨回合窗口无效。每个时距分别归一化，再平均。 |

训练时不把绝对真值、接触标签、UWB 或目标喂给 GRU。PPO 与里程计分离优化。末尾约 1/8 环境只用于里程计验证，仍可参与 PPO。每个验证窗口比较同一条轨迹上全解析和全残差的相对误差。窗口重叠，不能当作独立回合。损失用每步 2 mm 和 5 mrad 乘窗口长度平方根作尺度，默认 Adam 学习率 3e-4，梯度范数上限 1。

## 4　推荐操作顺序

**先保留在跑基线。** 若必须腾一张卡，优先保存并暂停 PFF15-V2，再用这张空闲卡跑独立监督。以下例子用物理卡 6，启动前确认空闲。不要把原训练目录当成新目录。

```bash
export CUDA_VISIBLE_DEVICES=6
python -m long_t1.isaac.train_odom --checkpoint "$SPATIAL_CK" \
  --scene toy_empty_full --num-envs 256 --steps 128 --iterations 500 \
  --out runs/odo09/shadow
```

冻结 Actor，GRU 增益 0。先看 `odometry.jsonl` 中的 `odo_n_100`、`odo_base_xy_100_m`、`odo_gru_xy_100_m` 以及对应 yaw。若原策略尚在短程停车，可换 `toy_empty_brake`。固定场景不改源 PPO 课程。每 50 轮和末轮原子保存组合 `latest.pt`。恢复旁路时指定该文件并用新目录，`odo_updates` 累加，`iteration` 是当前旁路段内编号。原 Actor 轮次另记为 `actor_iteration`。

**同权重做闭环对照。** 保持场景、布局和随机化相同。两种增益会改变实际轨迹，和同轨迹误差是两个问题。

```bash
for gain in 0 1
do
  python -m long_t1.isaac.evaluate --checkpoint runs/odo09/shadow/latest.pt \
    --episodes 128 --scene toy_empty_full --seed 3029 --layout-seed 6101 \
    --dr-mode checkpoint --odom-gain "$gain"
done
```

只有持续降低 0.5、1、2 秒 XY 漂移，yaw 没有变差，同时站稳和失败指标可接受，才建议接管。对已学过玩具的策略，在留出 `toy_l0_4` 布局复查后足 2 cm 命中、摆腿碰撞和零碰撞站稳。若漂移减小而后足没有改善，继续核对落点命令与触地配对以及动作跟踪。

```bash
# 继续监督，冻结 Actor，在 200 轮内将增益从已保存值增加至 1
python -m long_t1.isaac.train_odom --checkpoint runs/odo09/shadow/latest.pt \
  --scene toy_empty_full --iterations 200 --ramp-iters 200 --out runs/odo09/ramp

# 验收后可选。从原 PPO 轮次继续，并沿用独立的 GRU Adam
python -m long_t1.isaac.toy_train --resume runs/odo09/ramp/latest.pt \
  --train-odom --device cuda:0 --num-envs 512 --steps 64 --iterations 5000 \
  --out runs/odo09/joint
```

联合阶段每两个 64 拍 rollout 合成一次监督，保留原 PPO 批次大小。单独记录 `ppo_s`、`odo_update_s`，`update_s` 是两者合计。重启时与环境一起清空隐藏状态和未满 100 拍的片段。只更新 PPO 可用 `--no-train-odom`。固定回退可设 `--odom-gain 0`。旁路不会自动接管。

## 5　导出与复测

```bash
CK=runs/odo09/ramp/latest.pt
python -m scripts.export_actor --checkpoint "$CK" --output actor.onnx
python -m scripts.export_gru --checkpoint "$CK" --actor actor.onnx --output odom.onnx
```

上面两条命令必须使用同一检查点。工具检查接口、精度和文件大小，接口相同不能证明权重同源。导出为两个独立 FP32 图，合计必须小于 15,000,000 字节。GRU 图接收 51 维输入和 1×1×128 隐状态，返回未乘增益的残差与下一隐状态。宿主执行增益、积分、逐回合清零、ToF 投影和可选定位。PFF15 沿用独立导出工具。

[实验记录](ExperimentLog.md) · [play](../long_t1/isaac/play.py) · [训练](../long_t1/isaac/train_odom.py) · [监督与留出指标](../long_t1/odom_supervision.py) · [UWB](../long_t1/uwb.py)
