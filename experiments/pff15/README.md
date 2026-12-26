# T1 · 单文件 ONNX 预算实验

> 本目录保留早期预算实验。实际训练入口已移至仓库根目录。请先阅读 [本分支 PFF-Lite 训练和导出](../../docs/StagedTraining.md) 或 [原 PFF15 版本](https://github.com/ChRis98Wang/LoNG/tree/558b3d302727523c8e886fe0491ae9891fe3af0b) 与 [实验记录](../../docs/ExperimentLog.md)。

目标为单文件 FP32，严格小于 15,000,000 字节，batch=1，每次推理一个控制步。所有测试采用随机权重，不能用于机器人控制。本包不带模型、训练数据或两个项目的完整源代码。用浏览器打开 ../../docs/LoNG_T1_PFF_15MB.html 查看测量。

## 检查自己的文件

只需 onnx 和 protobuf。若达到或超过限制、有外置权重或未通过 ONNX 格式检查，进程会以非零状态退出。此命令只检查文件，不评价控制质量、数值精度或时延。

    python guard.py /path/to/actor.onnx

## 复现设置

在独立环境中，按 requirements.txt 所列版本安装依赖。测试使用 Python 3.12，PyTorch CPU 版，ONNX opset 18，固定输入形状。不同工具版本的结果会有差异。以下从本工具包目录启动，使用两个项目对应版本，可在此目录以外放置已有仓库。新克隆时使用空路径，不修改已有训练目录。

    git clone --single-branch --branch feat/long-toy-footholds https://github.com/ChRis98Wang/LoNG.git LoNG-probe
    git -C LoNG-probe checkout --detach 83bc85f3dff93ef4f07c80f9bd301f425517a199
    git clone --single-branch --branch isaaclab-3.1 https://github.com/ChRis98Wang/forget-me-not.git FMN-probe
    git -C FMN-probe checkout --detach 051db6f635a031e522620520ba9bc1d10fc5f15c
    export PYTHONPATH="$PWD/LoNG-probe:$PWD/FMN-probe"
    python labels.py
    python hybrid.py --ticks 1100
    python base.py --method probability clearance swing direct
    python native.py

所有测量用 ONNX 在临时目录中生成，结束后清理。只生成随机参数，严禁用于实机。给 hybrid.py 传入多组 --shape 可以比较结构。每组为 SRU 维度、Transformer 宽度、近期槽数和长期槽数。两层四头，FFN 宽度为 Transformer 宽度的两倍。下列最后一行故意测试超限，预期退出码非零。

    python hybrid.py --ticks 1100 --shape 448 128 40 160
    python hybrid.py --shape 384 128 40 160
    python hybrid.py --shape 512 128 40 160 --shape 512 96 40 160

若另有 Task FMN 和 Risk 工作树，分别运行以下命令替换 LoNG 导入路径。原版 T1 FMN 使用 native.py，和 LoNG Task FMN 是不同的模型。

    PYTHONPATH=/path/to/LoNG-task python base.py --method task
    PYTHONPATH=/path/to/LoNG-risk python base.py --method risk

- Task FMN · feat/toy-task-fmn-dr @ 5f965d30c99a78118e638c2a0cef2cf129c35fdb
- Risk · feat/long-risk-foothold @ 79a709af021ecc3a870c25a1bedae1f1ba3e661e

## 原型边界

- hybrid.py 复用 LoNG 的 GridEncoder、SRUCell、Lattice、MLP 与 FMN 的 ForgetMeNotMemory 记忆核心。输入 grid [1,2,40,30]、proprio [1,47]、goal [1,5]、phase [1,8]、timing [1,2]、estimated_step [1,3]、sru [2,1,H]、bank [1,M]。M 取 model.memory.state_dim。输出为 12 维动作均值、两个新状态及 250 维 logits。起始状态为零，逐步回送，回合结束清零。估计位移来自机载里程计，单位米、米、弧度，前一拍机身偏航坐标系。禁止使用仿真真值替代。深度投影、里程计、PD 和执行保护在图外。未重复接入原生 FMN 的深度编码器、里程计 GRU 和动作头。
- 此原型验证推理预算，尚未接入训练循环。_backbone_step 走单步推理语义，缓存默认 detach。要训练时需另实现序列梯度、跨回合复位和 PPO 的离散记忆槽选取回放。新帧标记控制写入，旧帧仍计算注意力。部署优化可按帧调度，不能由文件大小推断实时性能。
- labels.py 调用仓库原有 Lattice 和 PlacementLabels 所需的几何定义。GeometryTargets(boxes_cpu,device) 先预计算。传入 levels、pos、yaw、feet、candidates 和 roll_body。后者为每只后轮从触地至支撑结束的名义机身系 XY 位移 [B,2,2]，单位米。实际接入可由估计速度与名义支撑时长推算，需要验证。roll_body 不作为额外 Actor 输入。所有候选的训练标签都仅供损失计算。
- 250 个标签顺序为四足端点 100，四足摆动含端点 100，两个后轮触地至支撑结束 50。每脚沿用 Lattice 的 5×5 偏移排列。端点为 ±10 mm 均匀误差相交概率。摆动为名义路径 7 点命中则置 1，否则沿用端点标签。后轮保持轴向与赛道 Y 一致，用静态玩具盒与轮形扩张盒做扫掠相交，8×8 扰动积分。同一扰动贯穿整条线段。该参考实现用于离线复核，未优化大规模训练吞吐。弧线、轮轴偏转、打滑和实际接触力尚未建模。
- 三组 BCE 分别求均值后等权。推理时最大值只用于保守排序，沿用 0.35 启发式筛选阈值。四足 XY 与置信门合计 12 维，作为策略条件。三个风险值没有校准为真实碰撞率。没有可选点时关闭条件，不保证主策略停止。
- 所有尺寸都只对说明的导出版本及输入成立。部署前必须检查最终训练权重导出的文件，再验证目标设备时延、状态回放、足端误差、到达率和按行走距离归一化的碰撞率。
