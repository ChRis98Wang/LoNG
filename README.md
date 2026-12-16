# LoNG · QYRO T1 四足自主导航

给 T1 一个平面目标和终点朝向。固定 ToF 提供地形，50 Hz 循环策略输出 12 个腿部位置目标，两个后轮只施加阻尼。训练同时优化接触稳定和目标到达，四足相位可独立调节。

**当前状态**　MuJoCo 仿真、训练、存档、续训、无图形评估和相位扫描已经跑通。首轮短训只验证链路，6 次平地评估均超时。仓库不含可部署权重或真机驱动。

[开发与复现说明](docs/LoNG_T1.md) · [四足相位调参](docs/phase.md) · [相机与训练配置](configs/t1.toml) · [仿真模型来源](long_t1/assets/README.md) · [LoNG 论文](https://arxiv.org/abs/2612.15247)

## 1. 安装和预检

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

## 2. 训练与续训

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

## 3. 评估与调相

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

## 4. 首次测试

本地 Python 3.12、MuJoCo 4.1.0、PyTorch 2.8.0 CPU 完成 57 项测试及 512 维网络两轮更新。[参考步态复测](docs/results/phase_recheck.csv) 用 4 个独立起相，各走 8 秒。后腿相位 −0.03 周期可减少支撑误差，伴随横向漂移增加。此结论仅适用于直线 IK 诊断。[短训策略](docs/results/early_policy.csv) 尚无法到达终点。详见 [开发记录与差异](docs/LoNG_T1.md)。

本项目参考 [Fan Yang 等人的 LoNG](https://long-humanoid.github.io/)，独立实现针对四足 T1 的实验版本。仿真状态估计、ToF 外参、执行器响应和接触几何仍需硬件标定。
