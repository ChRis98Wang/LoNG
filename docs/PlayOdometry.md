# Play V16 · Isaac Lab 3.1 原生窗口

六路任务共用 `LoNG-Toy-T1-v0` 和 `ManagerBasedRLEnv`。回放默认用训练时的 Newton MJWarp 物理和 Isaac Lab 的 Newton GL 窗口，单环境运行。窗口保留原生视角操作，镜头随机器人平移。右上角只显示一幅可拖动的灰度 ToF。关闭主窗口即可退出。

在有桌面的 Isaac Lab 3.1 训练环境，进入本分支最新源码目录。可从旧目录直接读取权重。以下命令固定四个玩具的形状和位置，方便切换权重对比。

```bash
python -m long_t1.isaac.play --checkpoint runs/mixed14/4004/spatial/latest.pt \
  --scene toy_l0_4 --layout-seed 2026 --random-shapes --layout-variant 0
```

- 默认 `--backend isaaclab --device cuda:0`。省略场景和布局选项会读取存档场景。使用 `--episodes 5` 并去掉 `--layout-variant 0` 可采样不同布局。
- 主 ToF 来自头部 `tof_main`，288×190，光轴 Z，10 Hz。按 50 Hz 策略使用的曝光时间戳取出生成地形网格的那一帧。未交付或过期显示黑色，帧间保持上一幅有效图。近白远暗，空洞和量程外为黑，显示不修改网络输入。
- 玩具训练量程为 0.25–6 m。旧存档若不同则提示并沿用存档。仿真使用 87°×58° 视场、机身坐标 (0.286, 0, −0.014) m、向下 7.5°。视场和噪声参数沿用项目配置，仍需实机标定。默认 `--dr-mode checkpoint`，可选 `clean` 关闭扰动做对照。
- 原厂网格优先读本地，离线传 `--mesh-dir /path/to/meshes`。缺少本地文件时首次下载并校验约 45 MB。视觉层在回放临时目录生成，保留训练用碰撞体、光学坐标系和独立的地面与玩具射线网格。
- 录制用 `--video play.mp4`。无桌面时再加 `--no-window`，需要可用的 EGL 和 ffmpeg。仅在单独做 MuJoCo 对照时添加 `--backend mujoco --device cpu`。
- 需要旧版 UWB、风险图、落足和地图诊断时才加 `--dashboard`。以下历史示例已显式启用该选项。原生 Isaac Lab 窗口无需 OpenCV。

## 可选的 V15 诊断面板（仅限 `--dashboard`）

在更新后的 LoNG 源码根目录运行。可以直接读取原目录中的存档，无需迁移权重或重启训练。原来单独复制出来的 Play 目录可能还在导入旧代码。

```bash
python -m pip install -e '.[play]'
python -m long_t1.isaac.play --dashboard --backend mujoco --device cpu \
  --checkpoint runs/mixed14/4004/spatial/latest.pt \
  --scene toy_l0_4 --layout-seed 2026 --random-shapes --layout-variant 0 --uwb sim
```

把 `--checkpoint` 换成本机的实际文件。保留这组场景参数可在六路之间对比同一布局。默认 UWB 融合增益为 0。去掉 `--layout-variant 0`，再加 `--episodes 5`，即可观察多种布局。训练端用 `--backend isaaclab --device cuda:0`，可加 `--dr-mode clean`。

**一个窗口**　左侧是三维网格和仿真平面图，右上为本次决策可用的头部轴向深度。下方分别显示模型预测、实际输入策略的 40×30 地形网格、里程计与 UWB。三维区按住左键拖动旋转，滚轮缩放，R 复位。移动鼠标到深度图上可读像素坐标和米制 Z。空格暂停或继续，实时 UWB 流模式禁用暂停。按 Q 或 Esc 退出。录制用 `--video play.mp4`，无桌面时使用 `MUJOCO_GL=egl` 并加 `--no-window`。桌面和录制共用一张 1920×900 画布。

**如何看 ToF**　主 ToF 以 10 Hz 曝光，策略以 50 Hz 运行。帧号和帧龄跟踪送到策略的曝光，两个曝光之间深度画面会保持。图像按存档量程以对数色阶着色，深色为空洞或超量程。青线仅为显示辅助，使用当前有效像素拟合逆深度平面，勾出相对平面更近的连续回波。斜面、噪声或密集遮挡可能造成漏标或误标。青线不读取仿真布局，不进入 Actor，也不表示模型识别出了玩具。按 D 或启动时加 `--raw-tof` 可关闭青线。玩具离开视野后，对照 Actor terrain 中是否仍有记忆，再核对落足预测与实际触地。

**T1 原厂网格**　使用 [T1-V2 的上游版本](https://github.com/QyroTech/qyro-t1-urdf/tree/3a3a8b1bb31233f9add4362ccb9389821e85d86c/meshes)。可直接传 `--mesh-dir /path/to/meshes` 或设置 `T1_MESHDIR`，也可传 `--visual-urdf /path/to/T1-V2.urdf` 读取本地视觉文件。默认搜索项目附近的 `robot_source/meshes`、`toy/robot_source/meshes`、`qyro-t1-urdf/meshes`。缺少本地资源时首次从 GitHub 下载约 45 MB 的 17 个 STL，核对 Git blob ID，缓存在 `~/.cache/long-t1` 或 `$XDG_CACHE_HOME/long-t1`。离线机器请传完整的本地路径。网格不完整会明确报错。渲染模型只接收刚体位姿，仿真接触和头部传感器继续使用训练定义。

---

# T1-20261227-11 · 玩具课程、触地诊断与独立续训

**先检查保存阶段，再决定是否迁移。** 一直在空场停车的模型可以保留已学动作。进入玩具课程后，优先检查几何监督和脚落下的位置。GRU 旁路只学习里程计，冻结的 Actor 保留原来的训练阶段。

## 一次看清所有存档

在新版源码根目录，使用能导入 PyTorch 和 NumPy 的环境。命令只向终端输出可复制表格。每个文件单独检查，遇到无法读取的存档会点名，其他文件照常处理。

```bash
python scripts/audit_play_checkpoints.py /home/agiuser/hometrain/toy/runs/long-all-play
```

`保存阶段` 来自固定场景或存档的当前课程编号。`几何监督配置` 按阶段与权重配置判断，不能还原历史上的玩具样本总量。GRU 的更新数与 Actor 的 PPO 轮数分别列出。缺元数据时保留未知。对正在运行的任务，直接在训练服务器读取各自的 `metrics.jsonl`，不必等待下一次存盘。

```bash
python scripts/monitor_long.py --root "${RUNS_ROOT:?请设置训练输出根目录}" --port 16011
```

浏览器打开本机的 [16011 端口](http://127.0.0.1:16011/)。可重复指定挂载到该机的 `--root`。已有合并服务若使用独立前端，需要同步页面和字段白名单。先更新只读看板即可，不需要暂停训练。旧指标缺的晋级窗口、候选记录等数据要等新版训练写入。摘要与 TSV 都使用剪贴板。

## 课程到底在学什么

默认是单程目标导航，走廊横向范围为 ±0.55 m。每回合抽取目标，模型接收本体、相位、相对目标和主 ToF 派生的地形信息。仿真玩具几何用于标签、判定和审计。相同布局种子下，每级预生成一套静态布局，重置时不会给每个环境重新摆玩具。更换布局检验泛化很重要。

| 保存阶段 | 目标前向距离 | 玩具数 | 默认单窗判定 | 窗口 |
|---|---:|---:|---|---:|
| walk | 0.65–1.05 m | 0 | 到达且未失败 ≥75%，未失败 ≥90% | 512 局 |
| brake | 0.85–1.85 m | 0 | 站稳及合格成功均 ≥85% | 512 局 |
| full | 3.27 m | 0 | 站稳及合格成功均 ≥85% | 512 局 |
| toys L0 | 3.27 m | 4 | 站稳 ≥75%，合格成功 ≥50% | 2,048 局 |

每一级默认连续两窗通过才晋级，晋级后旧关尚未结束的回合不算入新关的窗口。固定场景关闭晋级。L0 到 L11 依次有 4、6、8、12、16、20、24、32、48、64、80、96 个玩具。训练页面的最近 100 轮均值与当前晋级窗有区别。空场内部编号 12、13、14 不代表玩具等级。

在全程目标中，前进至少到 x=3.12 m，距离 ≤0.14 m，航向误差 ≤0.10 rad，速度 <0.15 m/s，偏航角速度绝对值 <0.30 rad/s，连续保持 2 s 才站稳。默认允许最多 2 次事件且峰值 ≤60 N，仍受摔倒、出界、机身碰撞等独立终止条件约束。2 cm 命中原来用于统计和落点误差代价，没有单独的晋级门槛。

空场几何辅助损失的阶段系数为 0。Risk 仍可记录原始损失、Brier，风险分支还能收到控制梯度。没有正格时，不能用这几项验证识别效果。候选足印与玩具的几何重叠率用于诊断落足路线的训练样本覆盖，来源是仿真标签的有符号间隙 ≤0，实际碰撞仍由接触力独立计数。

## 为什么机身会径直前进

任务希望在向目标推进时用腿避开玩具。沿路线前进可以是正常行为。判断依据是摆腿、触地以及身体是否碰玩具。LoNG Risk 生成占据场和动作修正。Probability、Clearance、Swing 通过每只脚 5×5 个候选做局部修正。Locked 和 Spatial 会在摆动前后锁定候选，Spatial 还需要有效的空间观测记录。格点以名义落点为中心，间隔 3 cm，横纵各覆盖 ±6 cm。Clearance 的预测间隙低于 1 cm、Probability 的预测风险不低于 0.35 时，对应候选不合格。若所有候选均被拒，修正量为零，基础动作仍可继续。当前控制器没有保证落点误差的硬约束，也没有自动停车重规划。

```bash
python -m long_t1.isaac.play --dashboard --backend mujoco --device cpu \
  --checkpoint "${SPATIAL_CK:?请设置固定的 Spatial 检查点}" \
  --scene toy_l0_4 --layout-seed 2026 --uwb off
```

在新版代码根目录运行，直接引用旧目录存档。启动日志标明回放场景和保存场景。同一窗口下方为仿真真值全图、脚边放大图和落地统计。编号橙块是玩具，红色是接触，蓝色十字是选中的目标。各足名称旁的 n/25 表示四足候选各有多少格具备地形记录，只有 Spatial 提供该通道。支持度只表示观测时效。MuJoCo 在物理子步读取单接触法向力，以 0.5 N 和连续 20 ms 控制区间计事件。Isaac Lab 训练使用扣除地面后的净接触力，两者的峰值和事件数请分开比较。

- 候选长期无记录时，查盲区、里程计错位和记录时效。初始站位下尚未扫过足底区域很常见。
- 有记录但拒选多时，检查预测阈值及几何训练样本。错过锁定则检查相位与物理离地的时序。
- 已选而误差大时，比较锁定位置、下发关节命令和首次触地坐标。分开查看后脚按已选落点与按全部运动落地计算的 2 cm 无碰率。拒选也进入后一个分母。

## 先做一条独立的四玩具续训

仅当阶段检查确认来自分阶段空场，且全程行走已可用时，建议先用 Spatial。请在空闲 GPU 的 Isaac Lab 训练环境运行，变量指向原始 PPO 检查点。新目录要为空。命令保留网络、优化器和原有轮次，清空晋级计数，从 L0 新增 500 轮。下一次常规续训只用新目录的 `--resume`。已经进入玩具课程的存档会拒绝重复迁移。

```bash
python -m long_t1.isaac.toy_train \
  --resume "${SPATIAL_CK:?请设置原始 Spatial 训练检查点}" \
  --toy-transfer --rear-clean-min 0.20 --layout-seed 2026 \
  --out runs/spatial_toy11 --iterations 500 --device cuda:0
```

单独的 `--toy-transfer` 沿用原成功条件。`--rear-clean-min 0.20` 仅用于 Locked 或 Spatial。该试验启用零碰撞成功条件，沿用配置中的零碰奖励，增补失准或有可行参考却漏选时每足 0.02 的一次性代价。晋级第二项要求单局零碰站稳、后足有运动落地，且其中至少 20% 落在已选点 2 cm 内并且摆动与落地无碰。按局记录 `precision_qualified`。L0 仍要求站稳 ≥75% 且精准达标局占比 ≥50%。20% 为初期诊断值，远低于最终验收预期。短训用于观察样本与执行链路，不能保证晋级。对照实验仅用 `--toy-transfer` 并更换输出目录，避免混淆迁移和奖励的作用。

## 检查记忆与评估

```bash
python scripts/probe_toy_memory.py --spatial-ttl-s 6
python scripts/probe_toy_memory.py --spatial-ttl-s 8
python -m long_t1.isaac.evaluate --checkpoint runs/spatial_toy11/latest.pt \
  --scene toy_l0_4 --layout-seed 2027 --episodes 128 --dr-mode full --device cuda:0
```

传感器检查只让水平机身沿中线匀速平移，脚不运动。后轴到达每个玩具的纵向位置时，在玩具中心查询记忆高度。对照在 [实验记录](ExperimentLog.md) 中。可对同一存档分别用 Play 和 evaluate 的 `--spatial-ttl-s 6` 或 `8` 覆盖时效，保持其他设置相同。训练端仅允许在新训练或独立迁移时改动，默认仍为 6 s。GRU 存档另做增益 0 和 1 的配对评估。对比不同课程时，固定评估场景、目标分布、随机化档位，并同时报告零碰站稳、后足选点覆盖、2 cm 无碰率与接触次数。

# T1-20261227-10 · MuJoCo 与 Isaac Lab 双后端

[独立技术报告，下载 HTML 后用浏览器打开](LoNG_T1_Play_Report.html)

从仓库根目录运行，CK 指向固定的 T1 toy 检查点。MuJoCo 路径可以单独在 CPU 机器上运行，无需安装 Isaac Lab。

```bash
python -m pip install -e '.[play]'
export CK=/path/to/latest.pt

# MuJoCo 单窗口同时显示三维网格、 ToF、UWB、Actor 地图和预测
python -m long_t1.isaac.play --dashboard --backend mujoco --checkpoint "$CK" --scene toy_l0_4 --uwb sim

# Linux 无桌面，需 EGL 和带 libx264 的 ffmpeg
MUJOCO_GL=egl python -m long_t1.isaac.play --dashboard --backend mujoco --checkpoint "$CK" --scene toy_l0_4 --uwb sim --no-window --video mj-play.mp4

# 训练端同源的 Isaac Lab Manager
python -m long_t1.isaac.play --dashboard --backend isaaclab --checkpoint "$CK" --scene toy_l0_4 --uwb sim
```

MuJoCo 内使用 T1 XML，自由基座、12 个位置伺服和两个被动后轮。按检查点物理频率步进，要求为 200 Hz 整数倍。四次插值构成一个 50 Hz 控制步。策略读本体和按头部标定计算的 288×190 光轴深度，几何射线只与地面和固定玩具盒求交，三维展示相机不进入策略。在同一窗口内可转动视角、按 Q 退出和按空格暂停。Linux 无桌面只录制时不需要 OpenCV 窗口。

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
python -m long_t1.isaac.play --dashboard --checkpoint "$RISK_CK" \
  --scene toy_l0_4 --uwb sim --no-window --video risk-4.mp4

# 有桌面且已装带 GUI 的 OpenCV。空格暂停，Q 或 Esc 退出
python -m long_t1.isaac.play --dashboard --checkpoint "$SPATIAL_CK" --uwb sim
```

不指定场景时使用检查点所处课程，无法解析时会要求显式指定。支持 `--dr-mode clean|checkpoint|full`，默认 checkpoint。默认 50 Hz 控制、25 fps 输出，可设 `--fps 10` 降低绘制开销。`--speed` 只影响窗口播放速度。离线视频保留仿真时间。每回合结束打印可复制 JSON，含原因、用时、到达、站稳、碰撞以及局部里程计终点误差。面板只挂接在 play 入口。

| 面板 | 如何读 |
|---|---|
| Head ToF | 头部唯一的 tof_main，288×190，10 Hz，沿光轴 Z。展示本次决策已收到的深度及曝光编号、帧龄。等待和过期时留空。 |
| Odometry & UWB | 青色 Pose 为导航估计，蓝色 UWB 为对齐后的定位点，黄色 Goal 为目标。显示米制 XY、来源、有效性和帧龄。底栏距离从本拍 Actor 的目标向量还原。 |
| Actor terrain | 实际输入的 40×30 双通道栅格，格长 5 cm。Spatial 的支持度包括历史记忆，可能在当前 ToF 中已看不到。 |
| Model prediction | 与本拍动作共用一次前向。主干和循环状态只推进一次。具体语义见下表。 |
| T1-V2 / SIM TRUTH | 用仿真刚体位姿和场景几何绘制的三维网格、俯视和足端位置，仅用于核对执行。没有额外相机输入。 |

| 检查点 | 热图语义 |
|---|---|
| LoNG Risk · occupancy-v2 | 27×20 点占用预测，sigmoid 后显示。格子峰值无法直接当作下一步触碰概率。旧版池化模型需按旧标签解释。 |
| Probability | 每足 5×5 候选的落地几何风险 |
| Clearance、Locked、Spatial | Clearance 输出带符号净距，单位 cm。Probability 变体仍显示风险。Spatial 无支持的格子留空。锁点跨拍保持，当前候选不代表实际锁点。 |
| Swing / PFF15 | 落地、摆动各分量的最大值，PFF15 后轮还包含滚动分量。最大值不等于联合事件概率。 |
| Direct 或关闭预测头 | 显示无输出 |

空场阶段关闭几何监督。把空场权重切到 4 个玩具可查传感器、几何和连线，不能据此证明避障。启动日志中的 None 表示几何监督历史未知。要验证概率，使用有玩具、正格非零的留出布局，分开报告正负格、Brier、可靠性曲线和实际碰撞。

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
python -m long_t1.isaac.play --dashboard --checkpoint "$RISK_CK" \
  --uwb csv --uwb-csv uwb.csv --uwb-origin 12 8 --uwb-yaw-deg 90 \
  --uwb-gain 0 --no-window --video uwb-monitor.mp4

# Linux 实时管道不带表头，每行 t_s,x_m,y_m[,quality]，在回合启动时同步时钟
your_uwb_reader | python -m long_t1.isaac.play --dashboard --checkpoint "$RISK_CK" \
  --uwb stream --uwb-origin 12 8 --uwb-yaw-deg 90 --uwb-gain 0

# 先在相同仿真条件下只改增益，复查输入和站稳
python -m long_t1.isaac.play --dashboard --checkpoint "$RISK_CK" --scene toy_l0_4 \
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
