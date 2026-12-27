# LoNG · QYRO T1 四足自主导航

## V19 · 从零训练落足执行与整腿避碰

保留 V17 的严格接触终止。先验证空场指定落足能不能执行，再用两个相同课程的策略比较几何监督和实际碰撞反馈。命令使用 Isaac Lab 3.1 Manager、Newton MJWarp、头部主 ToF 288×190、GRU 联合监督。三组均从零初始化，输出目录必须是新的或空的。

| 实验 | 训练问题 | 第一项检查 |
|---|---|---|
| `precision` | 只在空场，每腿每次摆动随机给一个非中心目标 | 同一条命令的 `selected_coverage`、`selected_error_mm`、`selected_hit_rate_2cm` |
| `geometry` | 主 ToF 记忆能否让整条腿避开玩具 | 有效观测比例、选点接受率、后脚无碰命中率与每局碰撞 |
| `field` | 在几何可行的候选中，历史执行结果能否进一步降低碰撞 | `leg_supervised`、`leg_positive`、`leg_event_brier`，同一存档开关经验风险重排 |

### 单卡目标 20 GiB 的启动方案

建议替换三路，旧任务保留权重和日志。优先保留 2101/4 Swing、4004/0 Spatial、2101/5 Locked 作对照。先确认拟替换的卡已空闲，脚本不会停止进程。每台机器在仓库根目录运行对应命令。

| 主机与物理卡 | 旧任务 | V19 实验 | 首次标定环境数 |
|---|---|---|---:|
| 4004/2 | Risk | Precision | 608 |
| 2101/3 | Clearance | Geometry | 576 |
| 2101/1 | Probability | Field | 576 |

```bash
# 4004
python scripts/train_leg19.py 4004 --target-gib 20 --launch

# 2101，两个任务会在各自的卡上同时试跑并选用相同的环境数
python scripts/train_leg19.py 2101 --target-gib 20 --launch
```

不带 `--launch` 仅预览。改用 `--probe` 只做显存标定。只换两路时，4004 的命令照旧，2101 加 `--jobs geometry`。日后单独启动 Field 可能选出不同的环境数。需要严格配对时一起标定两路。可用 `--root` 更改根目录，正式输出默认在 `runs/leg19/<主机>/<实验>`，控制台日志在同级的 `<实验>.log`。每个正式进程从零开始，默认 50,000 轮，记录 PID 后仍要检查首轮输出。

每档跑 12 个真实训练迭代，跳过两轮预热后按整卡显存中位数选档，默认目标 19–21 GiB，要求采样峰值距总容量至少 2 GiB。每秒左右用 nvidia-smi 采样一次，可能漏掉短时峰值。环境数以 32 为单位调整，最多试五档，正式运行只用实际通过的档位。找不到共同档位时保留测试日志并退出。标定只覆盖早期课程，需在玩具比例上调和 GRU 开始接管时复查显存及有效吞吐。详见[标定实验记录](docs/ExperimentLog.md#leg19-vram)。

### 手动指定环境数

在仓库根目录、已配置 Isaac Lab 的终端执行。每条训练命令占用一张卡，0 是示例物理卡号。在不同终端选空闲卡运行。先开 Precision 和 Geometry，Field 可并行用第三张空闲卡。默认先用 256 环境确认资源，再按实测吞吐和显存调节。

```bash
run_leg19() {
  CUDA_VISIBLE_DEVICES="$1" python -u -m long_t1.isaac.toy_train \
    --leg-trial "$2" --out "runs/leg19/$2" --device cuda:0 \
    --num-envs 256 --steps 64 --epochs 3 --minibatches 4 --lr 2e-5 \
    --seed 2026 --layout-seed 2026 --iterations 50000
}
run_leg19 0 precision
# run_leg19 1 geometry
# run_leg19 2 field
```

Geometry 和 Field 从第一轮就有 L0 四玩具环境，初始比例 10%，随后按轮次增至 85%。玩具等级按玩具回合表现单独推进。空场行走、停车不会贡献经验碰撞标签。Precision 全程空场，只用来验证执行，不能作为自主避障 Actor 导出。三组均不需要额外的 GRU 预训练存档。

```bash
python scripts/check_knee_geometry.py --leg19
python -m long_t1.isaac.evaluate --checkpoint runs/leg19/precision/latest.pt \
  --scene toy_empty_full --episodes 64 --device cuda:0 --odom-gain 0

# 先选一个固定存档。训练中不要在两次评估之间重新读取滚动更新的 latest.pt。
field_ckpt=runs/leg19/field/latest.pt
snapshot=$(mktemp --suffix=.pt)
cp "$field_ckpt" "$snapshot"
eval_leg19() {
  python -m long_t1.isaac.evaluate --checkpoint "$snapshot" \
    --scene toy_l0_4 --episodes 64 --seed 3029 --layout-seed 2026 \
    --random-shapes --dr-mode checkpoint --odom-gain 0 --device cuda:0 "$@"
}
eval_leg19
eval_leg19 --disable-event-ranking
```

监控器继续使用原入口和复制导出。混合课程的首次锁定、接受命令和已配对监督样本是三个不同的数。只看最终成功率无法定位脚边无观测、选点被拒或触地未确认。详见[实验记录、指标口径与短测](docs/ExperimentLog.md#leg19)。

## V18 · 检查整条腿的碰撞风险与撞后恢复

先运行 `python scripts/check_knee_geometry.py`。该脚本在 CPU 上复现足端标签与整腿碰撞的差别，扫描后轮候选，并测量初始落足支路的关节目标能产生多大的足端位移。无需存档。

在 Isaac Lab 3.1 环境运行以下独立评估。将两个变量指向保留的原始存档，指定一张空闲 GPU。每个任务只加载一次权重，沿同一条轨迹记录原判定 A 和继续仿真的 B。只在终端输出，训练进程与存档保持原状。

```bash
probe_knee_recovery() {
  CUDA_VISIBLE_DEVICES=0 python scripts/audit_toy.py --probe 64 --knee-ab \
    --device cuda:0 --scene toy_l0_4 --layout-seed 2026 --seed 3029 \
    --dr-mode checkpoint --odom-gain 0 --expect-iteration "$1" "$2"
}
probe_knee_recovery 2710 "${SWING_PT:?请设置 Swing 存档路径}"
probe_knee_recovery 2510 "${CLEARANCE_PT:?请设置 Clearance 存档路径}"
```

`--expect-iteration` 在启动仿真前检查存档内轮次。只有滚动更新的 `latest.pt` 时，去掉此参数及其轮次值即可进行新一轮配对，以实际加载的轮次为准。旧日志无法重建旧权重。去掉 `--knee-ab` 保留 V17 严格终止。详见[实验条件、证据与局限](docs/ExperimentLog.md#knee18)。

## V17 · 先用现有存档定位非足接触

在更新后的 `feat/long-spatial-gru-odometry` 工作目录使用 Isaac Lab 3.1。选一张空闲卡，以下以本机可用的 GPU 6 为例。每条命令独立评估一个存档，仅读取权重，结果打印到终端。诊断会直接读取 Newton 的接触对象，不修改训练进程或存档。

```bash
for task in swing clearance; do
  CUDA_VISIBLE_DEVICES=6 python scripts/audit_toy.py --probe 64 --device cuda:0 \
    --scene toy_l0_4 --layout-seed 2026 "runs/mixed14/2101/$task/latest.pt"
done
```

先比较非足接触的**规则、刚体、触发对象、力和前一帧倾角**，再看越界方向及越界前有无玩具接触。将场景换成 `toy_empty_full` 可做空场对照。同一方法若要跨场景比较，选定同一轮存档，避免运行中的 `latest.pt` 发生变化。

已有训练日志可用 `python scripts/audit_toy.py --stage toys --recent-episodes 2048 runs/mixed14/2101/clearance`。旧日志只能统计已经写入的标签。V17 训练默认记录姿态和受力，直接跟踪接触对象需要在启动训练前设置 `LONG_CONTACT_PAIRS=1`。详见[实验记录与判读](docs/ExperimentLog.md#contact17)。

## Play V16 · Isaac Lab 3.1 原生回放

在训练环境中运行。默认打开一个 Newton GL 窗口，显示原厂 T1 Mesh 和右上角的灰度主 ToF。把路径换成要看的权重。

```bash
python -m long_t1.isaac.play --checkpoint runs/mixed14/4004/spatial/latest.pt \
  --scene toy_l0_4 --layout-seed 2026 --random-shapes --layout-variant 0
```

[回放说明与离线网格](docs/PlayOdometry.md) · [实验记录](docs/ExperimentLog.md)

## T1-20261227-14 · 从六路现有权重切换到混合课程

在原训练仓库使用相同的 Isaac Lab 3.1 环境。沿用 4004 的 GPU 0 Spatial、2 Risk 和 2101 的 GPU 1 Probability、3 Clearance、4 Swing、5 Locked。新入口读取各自的 `runs/fresh13/<机器>/<任务>/latest.pt`。先在每台主机运行只读预检，核对保存轮次和 GRU 更新数。默认输出 `runs/mixed14`，监控器端口 16012。预检不占用训练 GPU，不停止任何进程。

```bash
git pull --ff-only
HOST_ID=4004  # 在 2101 上设置 HOST_ID=2101
python scripts/train_mixed14.py "$HOST_ID" --check --monitor
```

预检通过后，等旧任务完成最近一次保存并释放对应 GPU。在同一终端执行下列命令。短测迁移到独立子目录并验证三轮更新，随后正式任务重新读取原始存档。正式训练截至全局第 50,000 轮。每条任务会打印 PID 和日志路径，启动后以首条 `metrics.jsonl` 确认更新。

```bash
python scripts/train_mixed14.py "$HOST_ID" --launch --smoke &&
python scripts/train_mixed14.py "$HOST_ID" --launch --monitor
```

只重开监控器用 `python scripts/train_mixed14.py "$HOST_ID" --monitor`。只迁移指定卡可在相应命令追加 `--jobs spatial risk` 等本机任务名。非默认数据路径使用 `--source-root /path/to/fresh13`，目录下面应有机器编号。重跑使用新的 `--root`，例如 `--root runs/mixed14b`。保留原目录和旧存档。已在混合课程训练的任务也可指定混合存档所在的根目录继续至总目标轮次，需选新输出目录。

| 全局轮次 | 空场行走 | 空场停车 | 玩具 | 玩具接触及接近惩罚倍数 |
|---|---:|---:|---:|---:|
| 1–500 | 90% | 0% | 10% | 0.25 |
| 501–1,000 | 60% | 20% | 20% | 0.40 |
| 1,001–2,000 | 30% | 20% | 50% | 0.65 |
| 2,001–4,000 | 10% | 20% | 70% | 0.85 |
| 4,001 起 | 5% | 10% | 85% | 1.00 |

比例按并行环境槽位分配，停车组约各半练短程和全程。仅在回合重置时切换，监控器会同时显示计划比例和实际比例。空场存档从随机四玩具 L0 开始混训。玩具组按原有 12 级标准独立晋级，严格零碰撞条件保留。几何辅助损失只计算玩具帧。GRU 先比较留出轨迹，再在部分模拟环境中开启增益对照。逐档批准或退回的条件见[实验记录](docs/ExperimentLog.md)。

## T1-20261227-13 · 六路从零训练（旧版）策略和 GRU 里程计

在两台机器各自的 Isaac Lab 3.1 环境中，从本分支仓库根目录执行。先确认指定卡空闲。脚本不会停止旧进程，也不会读取旧存档。

| 机器 | GPU 与任务 |
|---|---|
| 4004 | 0 Spatial，2 Risk |
| 2101 | 1 Probability，3 Clearance，4 Swing，5 Locked |

六路都使用同一套随机玩具课程。每路用本机 PPO 采集的数据独立训练一个 GRU，拥有独立优化器，随本路策略写入 `latest.pt`。每 2 轮合并 128 步做一次监督更新，默认 256 个环境全部参与 PPO，其中 32 个仅用于 GRU 的验证，不参与 GRU 梯度计算。GRU 的仿真位姿仅用作监督标签。训练全程 `odo_gain=0`，导航使用解析里程计，GRU 仅参与监督和对照。不会自动开启修正。

每台机器单独设置 `HOST_ID`。仅执行第一条 Python 命令可预览任务。短测会等待本机各路完成随机 L0 的 3 轮更新，验收通过才执行最后一行正式启动命令。

```bash
HOST_ID=4004  # 在 2101 上改成 HOST_ID=2101
python scripts/train_fresh12.py "$HOST_ID"
python scripts/train_fresh12.py "$HOST_ID" --launch --smoke &&
python scripts/train_fresh12.py "$HOST_ID" --launch --monitor --port 16011
```

沿用 `scripts/train_fresh12.py` 入口，输出改到独立的 `runs/fresh13`。短测逐路检查 `odo_updates` 为 0、1、1，第二轮损失和梯度有限，并重读最后的 GRU 权重和优化器。若任一路未通过，当前机器上的正式训练不会由上述命令启动。

短测默认每卡 16 个环境，写入 `runs/fresh13/smoke/<机器>/`。正式训练每卡 256 环境 × 64 步，50,000 轮，从空场行走开始。短测权重不参与正式训练。日志位于 `runs/fresh13/<机器>/<任务>.log`，指标与存档在同名子目录中。PID 只代表后台进程已创建，请核对首轮 `metrics.jsonl`。如需重跑，给相应命令指定新目录 `--root runs/fresh13b`。显存紧张可在正式命令追加 `--num-envs 128`。

每台机器的监控器监听本机 `127.0.0.1:16011`，远程查看可用 SSH 端口转发。仅重开监控器用 `python scripts/train_fresh12.py "$HOST_ID" --monitor --port 16011`。查看当前阶段、玩具数、晋级窗口、停车练习上限和 0.5、1、2、4、6、8 秒 GRU 与解析里程计留出误差。复制摘要时也包含课程。参见[实验记录](docs/ExperimentLog.md)。

## 历史实验

> **T1-20261227-11 · 玩具课程与后足触地诊断**　[检查所有存档、看板与续训命令](docs/PlayOdometry.md) · [实验记录](docs/ExperimentLog.md)

> **T1-20261227-10 · MuJoCo 原生三维闭环与 Isaac Lab Manager**　[运行命令](docs/PlayOdometry.md) · [技术报告 HTML](docs/LoNG_T1_Play_Report.html) · [实验记录](docs/ExperimentLog.md)

> **T1-20261227-09 · Play 与 GRU 里程计**　[回放、UWB 米制 XY、训练和接管对照](docs/PlayOdometry.md) · [本次实验记录](docs/ExperimentLog.md#t1-20261227-09--传感器回放和残差里程计)
>
> `python -m long_t1.isaac.play --dashboard --checkpoint /path/to/latest.pt --uwb sim --no-window --video play.mp4`。默认仅显示 UWB。旧策略保持解析里程计。

> **T1-20261226-08 · 落足、PFF15 与可选空间锁点**　[单卡测速与续训](docs/Performance08.md) · [空间锁点与后足实验](docs/SpatialLock.md) · [实验记录](docs/ExperimentLog.md)

> **T1-20261226-02 · 分阶段训练**  
> 四种落足头与 PFF15 共用训练入口，PFF15 需显式指定 `--foothold-method pff15`。新训练从空场开始，旧检查点按原课程续训。请优先使用 [七路启动与验证](docs/StagedTraining.md) 和 [实验记录](docs/ExperimentLog.md)。下文历史参数仅用于复现旧版。

## 玩具间精准落足 · 四种方案

[训练命令、技术方案、2 cm 落足指标和留出地图评估](docs/TOY_PLACEMENT.md)

| 方法 | 预测目标 |
|---|---|
| `probability` | 每足 25 个候选的足印相交概率 |
| `clearance` | 候选足印到玩具的有符号水平净距 |
| `swing` | 落地风险和含 7 个摆腿采样点的路径风险 |
| `direct` | 每足连续二维偏移和有效性 |

以下命令使用同一个分支，按可见卡数自动分配四个独立训练进程。每个方法保存各自的日志和检查点。先激活装有 CUDA 版 PyTorch 的 Python 3.12 环境。

```bash
python -m pip install -e '.[lab,test]'
python scripts/train_placements.py --gpus 0,1 --dry-run
python scripts/train_placements.py --gpus 0,1 --envs 128 --minibatches 4 --iterations 2000
```

单独跑其中一种时，使用 `python -m long_t1.isaac.toy_train --foothold-method swing --device cuda:0 --num-envs 128 --minibatches 4 --out runs/swing`。保持头部单 ToF、腿轮里程计和 50 Hz 策略。仿真足心、玩具位置和接触力只用于训练及评估。几何相交概率尚未校准为真实碰撞概率。

## 原始 Risk 基线 · LoNG-Toy-T1-v0

使用 Python 3.12、Isaac Lab 3.1、Newton 1.9 和 MJWarp 4.1。环境注册到官方 `ManagerBasedRLEnv`。下文旧版导航基线使用独立入口，不能替代本分支的训练命令。

```bash
python -m pip install -e '.[lab,test]'
python -m pytest -q
python -m long_t1.isaac.toy_train --device cpu --num-envs 8 --steps 8 --smoke --iterations 1 --out runs/check
python -m long_t1.isaac.toy_train --device cuda:0 --num-envs 128 --steps 64 --minibatches 4 --iterations 2000 --out runs/risk
python -m long_t1.isaac.toy_train --resume runs/risk/latest.pt --out runs/risk --iterations 500
python -m long_t1.isaac.evaluate --checkpoint runs/risk/latest.pt --scene toy_l0_4 --episodes 16 --layout-seed 9481 --device cuda:0
python -m scripts.benchmark_t1 --device cuda:0 --batch 16
```

### 落足风险场

12 级从 4 到 96 个玩具，布局、射线、重置和标签共用同一车道。单程目标 x=3.27 m，横向限于 ±0.40 m。到达要求 x≥3.12 m 且平面误差≤0.14 m。`reached` 仅记录曾到达。课程的两项门槛分别看保持终点位姿并站稳 2 秒的比例（`settled`），以及站稳且碰撞合格的比例（`success_rate`）。默认允许最多 2 次、峰值不超过 60 N，严格模式要求零碰撞。最后一个控制步的接触也参与结算，合格奖金只发一次。旧检查点续训沿用等级并清空旧统计窗口。固定场景的随机化强度由指定场景决定。

评估默认 `--dr-mode full`，视觉扰动按完整进度及当前等级的轻重比例采样。`checkpoint` 恢复保存的视觉进度，`clean` 关闭本任务的物理和视觉随机化。三个模式均使用传感器里程计。

新训练将接近惩罚从 4 cm 开始，间隙为零时满罚。前足按球体、后轮按半径 70 mm、宽 30 mm 的圆柱估计间隙，近似轮轴与车道横向平行。实际碰撞仍按 Newton 的接触力统计。旧检查点恢复保存的距离阈值，几何和结算规则使用当前代码。建议用新实验比较改动前后的结果。

风险标签使用相对场地地面的高度，避免趴低时把平地误标。27×20 预测区域从 40×30 的第 0–26 行、第 5–24 列裁出。用关节正运动学、重力和摆动剩余时间估计四足采样位置，外推最多 120 ms。风险概率和梯度经零初始化、有界残差修正 12 个关节动作，概率在残差路径上停止反传。新训练采用 `occupancy-v2`，以格心占用做 BCE 监督，前足直接采样，后轮按投影覆盖长度加权一次。无版本标识的旧权重继续使用旧软标签和池化。`--risk-weight 0` 同时关闭风险监督、动作残差和风险标签采集。这是短时近似，尚无落足精度保证。

物理和视觉扰动按等级采样。Newton 写入滑动摩擦、质量、惯量、质心、增益、力矩上限和关节参数。外推力按线冲量近似。配置中的滚动摩擦、接触阻尼比和外力矩未接入。配置仅支持单程和默认场地几何。大规模训练若受 12 车道的建模开销限制，可以指定 `--scene toy_l0_4` 仅生成一条车道做性能测试，固定场景不升降级。

### 如何判断能否上机

- 本分支新检查点使用 `t1-odo-z-v1`。旧检查点即使维度相同也不得直接续训。原导航基线仍保留仿真真值观测。
- `long_t1.shadow.Shadow.load(path, [x, y, yaw])` 用起始朝向坐标系的单个目标初始化。调用 `step(now, gyro, gravity, q, dq, wheel, depth_z=..., exposure=...)`。时间共用单调时钟，单位 s。关节按 FL、FR、RL、RR 排列，每腿 roll、pitch、knee，单位 rad 和 rad/s。后轮编码器为 RL、RR。陀螺仪为机体系 rad/s，重力为机体系单位向量。没有新图时省略两个深度参数。启动阶段仍需按 50 Hz 输入本体，首个重置后曝光的有效帧到达前返回 `None`，不得把它解释成零关节角。超时 300 ms 或运行中有效格不足时锁存故障。默认至少需要 12 个有效格，需用真机录包校准。
- 50 Hz 本体，10 Hz 头部主 ToF。输入为校正后的 190 行 × 288 列光轴 Z 米值，范围 0.25–6 m。默认安装在机身 (0.286, 0, −0.014) m，前向下俯 7.5°。真机要复核内外参、深度定义、输出延迟和时钟同步。仅使用起始目标、腿轮里程计、相位和历史动作。无接触力、全局位姿、真值速度或地形输入。干净观测和地形供价值网络、奖励和辅助训练使用。
- 回放入口只返回预测关节目标，无电机写入。时序异常、断流、无效图像和非有限输入会锁存错误，需要显式 reset。真机里程计打滑、时延和关节标定尚未验证。先核对实录与仿真输入，做留出布局闭环测试、急停和限幅测试，再考虑有保护的台架实验。
- 动作和反馈延迟用相邻采样线性插值。400 Hz 法向力历史扣除地面分量取各连杆峰值，按 50 Hz 控制步合并触碰。此方法假设车道里只有地面与玩具、机器人无自碰。它不提供逐玩具接触身份。
- 统一使用 5 cm 网格。相机每 5 步投影，帧间直接从曝光网格变换，移动时有栅格量化误差。地形查询按空间索引缩小候选集后精确检测。训练时固定随机布局种子，评估要更换 `--layout-seed`，避免把记住地图当成视觉泛化。
- 记录 `collect_samples_per_s`、`update_samples_per_s`、整轮 `samples_per_s`、CUDA 峰值显存、碰撞、零碰撞到达和里程计误差。首轮含编译成本。对比吞吐要固定 rollout 长度和优化步数，同时检查 KL 提前停止。显存不足先增加 minibatches 或减少环境数。CPU 验证覆盖了接触、超时重置和短训续训，不代表 GPU 性能或策略收敛。

## 旧版导航基线

给 T1 一个平面目标和终点朝向。固定 ToF 提供地形，50 Hz 循环策略输出 12 个腿部位置目标，两个后轮只施加阻尼。训练同时优化接触稳定和目标到达，四足相位可独立调节。

**Isaac Lab 3.1 任务** `LoNG-Navigation-T1-v0` 直接注册到官方 `isaaclab.envs:ManagerBasedRLEnv`，按四足速度跟踪样例拆分各项配置。训练与评估共用一个环境，保留 LoNG 双时间尺度 PPO。当前仅完成 CPU 短训和接口复测，尚无可部署策略。详见 [Isaac Lab 训练与技术可行性](docs/IsaacLab.md)。

[开发与复现说明](docs/LoNG_T1.md) · [四足相位调参](docs/phase.md) · [相机与训练配置](configs/t1.toml) · [仿真模型来源](long_t1/assets/README.md) · [LoNG 论文](https://arxiv.org/abs/2612.15247)

## 头部主 ToF

仅启用 `BASELINK/tof_main`，原生深度帧为 **288×190**（宽×高），10 Hz。在当前模型中，光心相对机身原点前移 286 mm、左右居中、下移 14 mm，向正前方下俯 7.5°。水平站立时，最近一排像素约在机身原点前 0.810 m 看到地面。前足正下方需要依赖历史信息。图示采用仿真参数，实机外参与视场仍需标定。

![主 ToF 的侧视、俯视与平地盲区](docs/figures/tof_main.svg)

[查看六个场景的原生深度帧](docs/figures/T1_tof_depth.png) · [相机定义](long_t1/isaac/camera.py) · [场景配置](long_t1/isaac/t1_env_cfg.py) · [Manager 任务项](long_t1/isaac/mdp)

## Isaac Lab 3.1 训练

在已有 Isaac Lab 3.1 的 Python 3.12 环境运行。默认使用 Newton + MJWarp，无需图形界面。已包含 [T1 USD](long_t1/assets/t1.usda) 及全部障碍物生成代码。

```bash
git clone https://github.com/ChRis98Wang/LoNG.git
cd LoNG
CUDA_VISIBLE_DEVICES=0 python -m long_t1.isaac.train \
  --device cuda:0 --scene curriculum --num-envs 128 --steps 64 \
  --hidden 512 --minibatches 8 --iterations 1000 --out runs/lab_base
```

建议先以 8 到 32 个环境测显存，再增大批次。旧默认分辨率的检查点在恢复时会提示并升级为 288×190。评估、续训、CPU 复跑、预热和相位对照见 [IsaacLab.md](docs/IsaacLab.md)。各进程请分开输出目录。下方保留早期独立 MuJoCo 的复核指令。

## 1. 独立 MuJoCo 基线安装和预检

Linux，建议 Python 3.12。私有仓库需先在开发机上配置有读取权限的 GitHub 账户。仓库已包含独立的简化 T1-V2 MJCF，无需原始 STL、ROS 或外部数据集。

```bash
git clone https://github.com/ChRis98Wang/LoNG.git
cd LoNG
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
python -m pytest -q
python -m long_t1.calibrate --hind-shift -0.03 0 0.02
```

NVIDIA 服务器将安装 CPU 版 PyTorch 的命令换为下行。先用 4 个环境检查，按吞吐量和内存再增加环境数。当前使用 CPU MuJoCo 仿真和射线检测，CUDA 用于网络计算。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

## 2. 独立 MuJoCo 训练与续训

以下第一条命令使用小网络检查完整流程。后面的对照组使用默认宽度 512。所有命令从仓库根目录运行。

```bash
python -m long_t1.train --hidden 64 --num-envs 4 --steps 64 \
  --iterations 2 --epochs 2 --minibatches 2 --out runs/smoke

CUDA_VISIBLE_DEVICES=0 python -m long_t1.train --device cuda \
  --num-envs 16 --steps 64 --iterations 100 --workers 4 --out runs/base

CUDA_VISIBLE_DEVICES=0 python -m long_t1.train --device cuda \
  --num-envs 16 --steps 64 --iterations 100 --workers 4 \
  --hind-shift -0.03 --out runs/hind_late

python -m long_t1.train --resume runs/base/latest.pt --out runs/base --iterations 100
```

这里的 100 轮用于采样和比较，不能据此假定收敛。两组实验要按相同样本数比较。续训时继承配置、参数、优化器和课程状态，重新初始化物理回合与循环记忆。修改网络宽度应开新实验。

- `runs/*/metrics.jsonl` 记录两路奖励、KL、裁剪比例、可见网格比例、采样与更新耗时。
- `runs/*/episodes.jsonl` 记录完成回合的到达、跌倒或碰撞、超时、接触误差和滑移。没有回合结束时不会写入新行。
- `latest.pt` 每 10 轮和正常结束时原子替换。每个实验用独立目录。
- 选用固定场景时加 `--scene flat`、`post`、`l_wall`、`u_wall`、`stairs` 或 `mixed`。默认按成功率升降级。

## 3. 独立 MuJoCo 评估与调相

```bash
python -m long_t1.evaluate --checkpoint runs/smoke/latest.pt \
  --scene flat --episodes 2 --seed 2029 --output runs/smoke/eval.json

cp runs/base/latest.pt runs/base/frozen.pt
python -m long_t1.sweep --checkpoint runs/base/frozen.pt \
  --frequency-hz 1.55 1.65 1.75 --duty 0.56 0.60 0.64 \
  --hind-shift -0.03 -0.02 0 0.02 --scene flat --episodes 8 \
  --seed 2029 --holdout-seed 3029 --csv runs/base/phase.csv
```

只在已经会行走的策略上解释扫描结果。所有候选都低于 50% 停稳成功率时，扫描器不推荐参数。平地过关后再用 U 形墙和台阶复测。可用 `--initial-phase 0.55` 交换首先进入摆动的对角组。

## 4. 早期独立 MuJoCo 测试

本地 Python 3.12、MuJoCo 4.1.0、PyTorch 2.8.0 CPU 完成 57 项测试及 512 维网络两轮更新。[参考步态复测](docs/results/phase_recheck.csv) 用 4 个独立起相，各走 8 秒。后腿相位 −0.03 周期可减少支撑误差，伴随横向漂移增加。[加入策略限幅后](docs/results/phase_clipped.csv) 排名反转，当前默认后腿零偏置。[短训策略](docs/results/early_policy.csv) 尚无法到达终点。详见 [开发记录与差异](docs/LoNG_T1.md)。

本项目参考 [Fan Yang 等人的 LoNG](https://long-humanoid.github.io/)，独立实现针对四足 T1 的实验版本。仿真状态估计、ToF 外参、执行器响应和接触几何仍需硬件标定。
