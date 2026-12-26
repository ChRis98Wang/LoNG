# T1 分阶段训练 · 七路复现

实验编号为 `T1-20261226-02`。每次改动在 [实验记录](ExperimentLog.md) 追加一节。下列命令均在相应分支根目录、已有 Isaac Lab 3.1 与 Newton MJWarp 的 Python 环境中执行。各分支使用独立 checkout 或 worktree。每个进程只看一张卡，卡号均为示例。运行前确认 GPU 空闲。不要在有训练进程的工作树中切换分支。

## 先做一次短测

在 `feat/long-pff-15mb` 或 `feat/long-toy-footholds` 执行。示例先用 16 环境、16 步做 3 轮更新，再验证恢复。短测只检查训练链路，不用于判断步态。

```bash
export PFF_GPU=6
CUDA_VISIBLE_DEVICES="$PFF_GPU" python -m long_t1.isaac.toy_train \
  --foothold-method pff15 --smoke --out runs/check_pff
CUDA_VISIBLE_DEVICES="$PFF_GPU" python -m long_t1.isaac.toy_train \
  --out runs/check_pff --resume runs/check_pff/latest.pt --iterations 1
```

其他方法将 pff15 换成方法名。在 FMN 与 Risk 分支省去 `--foothold-method` 和参数值。使用各自的短测目录。

## 正式训练

选择新的输出目录。旧版 `--resume` 读取检查点内原始配置，保留旧课程。新版续训同时恢复方法、课程、优化器及自适应学习率。续训的 `--iterations` 表示追加轮数。方法之间不能直接换头续训。

### 四种落足方法

在 `feat/long-toy-footholds` 运行。依次分配给 probability、clearance、swing、direct。启动器按可见 GPU 列表解析逻辑编号。预览命令可加 `--dry-run`。

```bash
python scripts/train_placements.py --gpus 1,3,4,5 --envs 256 --steps 64 \
  --iterations 50000 --out runs/t1_v2
```

### 新增 PFF15

在 `feat/long-pff-15mb` 运行。请指定 pff15，省略会使用原 Risk 入口。内存状态较大，先用 128 × 32，显存峰值与有效吞吐须实测。可通过 `--methods pff15` 单独使用批量启动器。

```bash
CUDA_VISIBLE_DEVICES="$PFF_GPU" python -m long_t1.isaac.toy_train \
  --foothold-method pff15 --num-envs 128 --steps 32 --iterations 50000 --out runs/t1_v2/pff15
```

### Task FMN 与 LoNG Risk

两个终端分别进入 `feat/toy-task-fmn-dr` 和 `feat/long-risk-foothold`。使用相同的训练设置，每 50 轮抽样计时。

```bash
# feat/toy-task-fmn-dr
CUDA_VISIBLE_DEVICES=0 LONG_PROFILE_EVERY=50 python -m long_t1.isaac.toy_train \
  --num-envs 512 --steps 64 --iterations 50000 --out runs/fmn_v2
```

```bash
# feat/long-risk-foothold
CUDA_VISIBLE_DEVICES=2 LONG_PROFILE_EVERY=50 python -m long_t1.isaac.toy_train \
  --num-envs 512 --steps 64 --iterations 50000 --out runs/risk_v2
```

## 判定与监控

| 阶段 | 目标 x | 时限 | 晋级条件 |
|---|---|---|---|
| walk | 0.65–1.05 m | 10 s | 到达且未失败 ≥75%，失败 ≤10% |
| brake | 0.85–1.85 m | 14 s | 合格站稳 ≥85% |
| full | 3.27 m | 22 s | 合格站稳 ≥85% |
| toys | 3.27 m | 22 / 20 / 18 s | 恢复原 12 级玩具规则，L0 要求站稳 ≥75%、轻碰合格且站稳 ≥50% |

空场连续两个 512 回合窗口达标才晋级。玩具课程沿用 2,048 回合窗口。重置时换场，未结束回合仍按原场景计分。空场内部编号 12–14 代表不同目标，均为 0 个玩具。可用 `--start-stage toys` 做跳过空场的独立对照。

距离 ≤0.14 m、x ≥目标 x −0.15 m、航向绝对误差 ≤0.10 rad、平面速度 <0.15 m/s、偏航角速度绝对值 <0.30 rad/s，连续 100 个 50 Hz 控制步才算站稳。轻碰合格还需事件 ≤2、峰值 ≤60 N，零碰撞成功另计。失格后保留减速和距离反馈，完成奖励只付给成功回合。旧版与新版的非足触碰终止语义不同，请在同版评估器和相同条件下单独核对。

```bash
python scripts/monitor_long.py --root runs --port 16008
python scripts/audit_toy.py runs/t1_v2/probability --samples 8192000
```

监控器在本机浏览器打开 http://127.0.0.1:16008 ，支持复制文本和 TSV。可重复传入 `--root` 汇集多个目录。审计命令打印到终端。以同阶段、相同采样量作对照，观察失败原因、最近距离、到达后剩余时间、最长连续停稳和中断条件，再查 `stop_kl`、`stop_exact_kl` 与 `effective_epochs`。自适应学习率在首遍未完成且 KL 拒绝时乘 0.65，完整低 KL 更新时乘 1.04。默认上下界为 1e-6 和 2e-5。

## 留出场景与导出

在相应分支评估该分支的权重。建议额外跑多个留出地图种子。每个并行环境只取首回合。示例使用 PFF15，评估命令对其他方法只需替换路径。

```bash
for scene in toy_empty_full toy_l0_4; do
  CUDA_VISIBLE_DEVICES="$PFF_GPU" python -m long_t1.isaac.evaluate \
    --checkpoint runs/t1_v2/pff15/latest.pt --episodes 128 --scene "$scene" \
    --layout-seed 3029 --seed 3029 --dr-mode full
done
python -m scripts.export_pff --checkpoint runs/t1_v2/pff15/latest.pt \
  --output runs/t1_v2/pff15/actor.onnx --ticks 1100
```

PFF15 仅在装有 onnx 和 onnxruntime 的环境中导出。FP32 单文件须小于 15,000,000 字节且逐步状态回送最大绝对误差 ≤1e-4。机载仍需准备 ToF 投影、里程计、目标变换和相位输入，维护 SRU 与记忆状态，并在回合开始清零。导出通过不能替代真机延迟和运动安全测试。
