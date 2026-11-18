# CAMPE 原论文协议＋UAV 基线

当前项目保留原论文 USV–AUV 环境和 CAMPE，在其上独立运行 UAV 飞行、视觉、海面感知与双向无线通信。UAV 观测仅记录，不进入控制器；水下初始化、观测、融合、通信调度、命令执行和捕获协议保持原实现。

活动系统仅有 `legacy` 与 `legacy_uav` 两种模式。此前的集中式三域环境、位置线索叠加、筛选脚本、报告和历史结果已迁往本地归档，后续信息融合以当前旁路基线另行扩展。开发约束见 [AGENTS.md](AGENTS.md)。

独立的主动感知／拓扑研究协议由 `run_topology.py` 运行，不接入原 `run_episode()` 的模式分派，也不改变上述两种基线。

## 三域协同进化：阶段式实现

`run_tri_domain.py` 是遵循上级 `TRI_DOMAIN_SPEC.md` 的独立入口。目前实施到 P0：
因果二域 C0、独立巡航 C1、显式 Oracle，覆盖 13 个场景实例。有限声纳、分层流、
目标深度、延迟水声遥测、UAV/RF 和证据广播均在新模块中实现。控制器和 USV
规划使用收到的缓存与估计几何；Oracle 是显式真值例外。

```bash
conda run --no-capture-output -n rlenv python run_tri_domain.py \
  --stage smoke --device cpu --max-steps 16 --seeds 1000

conda run --no-capture-output -n rlenv python run_tri_domain.py \
  --stage p0 --configs C0 Oracle --device cuda --seeds 1000-1019 \
  --shards 20 --max-parallel 4 --output results/tri_domain/p0_dev
```

G0 使用 520 回合完整开发矩阵，按种子配对、13 场景等权和 Student t 区间判定。
未通过时必须停在 P0；P1–P4 的方法与冻结不提前开放。开发运行只接受种子
1000–1019，正式实验和测试种子必须先验证冻结清单。CPU 只用于冒烟与报告。
分片可并行；仅当源码、配置、环境指纹一致时才复用完成回合。

结果包括 `metadata.json`、每回合 `trajectory.npz` 与 `metrics.json`、汇总表、
配对差值、`stage_gate.json`、图、`report_zh.md`、`calibration_log.md` 和权重哈希。
在已有目录重建报告：

```bash
conda run --no-capture-output -n rlenv python run_tri_domain.py \
  --stage report --device cpu --output results/tri_domain/p0_dev
```

## 主动感知与拓扑重构实验

新增协议使用 1 UAV、1 USV、4 AUV，允许 AUV–AUV 水声多跳；UAV 仍只经 RF 连接 USV。四种方法为 `fixed`、`random`、`heuristic`、`learning`，均比较 `follow` 和 `active` 两种飞行方式，两组均融合实际收到的视觉观测。拓扑动作限于最多四条水声边的树／森林，不代表任意冗余网状网络。

水声管理、逐跳状态上报、速度命令和适配状态流量共用 9000 B/s。管理面预留 20%，空闲额度可回收。节点必须实际收到拓扑版本与任务消息才可使用；每次转发计费并计入传播、序列化和处理时延。没有业务 ARQ，后续控制周期发送新样本和新命令。通信模块离线时不能收发或转发，保持最后收到的速度指令，艇体仍参与四艇任务和碰撞判定。

USV 只根据接收缓存规划和控制，没有即时远端位置或全局丢包计数输入。原共享 CAMPE 适配器需要同步四艇一步转移，因此只对已到达、同采样时刻的连续四艇遥测进行反馈；不完整的转移不更新适配器，不把迟报或零更新误当动力学变化。三种非学习方法和学习方法使用相同规则。

先做明确标记为调试的小规模 CPU 检查（学习组此时是未训练网络，不能用于性能结论）：

```bash
conda run --no-capture-output -n rlenv python run_topology.py \
  --stage smoke --device cpu --max-steps 16 --test-seeds 0 \
  --figures representative
```

完整训练、验证与评估需要宿主机 CUDA：

```bash
conda run --no-capture-output -n rlenv python run_topology.py \
  --stage all --device cuda --output results/topology/full_study
```

默认每个训练种子 100 万个 0.5 s 物理步，共三个训练种子；每 20000 步在独立验证集选择检查点。测试期冻结拓扑网络，CAMPE 骨干始终只读。主矩阵为无故障加六类故障各三档、两种 UAV 模式、30 个配对测试种子、三个非学习对照与三个学习模型，共 6840 回合；另外运行 12 回合固定种子的断边阶梯演示。训练、验证和测试使用互不重叠的种子空间。

也可分别执行 `--stage train` 与 `--stage evaluate --checkpoints <三个best.pt路径>`，使用不同输出目录；`--stage report --device cpu --output <既有目录>` 可重建统计图。`--methods`、`--faults`、`--levels`、`--test-seeds` 允许选择子矩阵，配置会写入元数据，不应将子矩阵称为完整研究评估。

结果全部位于 `results/topology/<运行标识>/`：训练曲线与独立拓扑权重、逐步轨迹、逐包事件、主表、配对差值、含右删失的恢复统计、PNG/PDF 时间过程和拓扑快照、中文报告。默认为预注册测试种子 0 生成代表图，`--figures all` 可为每回合绘图。完整实验耗时由训练和逐跳仿真速度决定，不会自动缩减训练步数或测试种子。

随机丢包、burst、单／多边断开、节点通信失效、局部 SNR 降低分别按三档注入。SNR→PER 是未按实测设备标定的抽象 logistic 模型；112 m 是原水声衰减尺度，不作为硬断边距离。强多链路故障隔离唯一 USV 网关，是不可恢复负对照。节点失效同时报告在线节点连通率与原始四节点覆盖率；不把故障节点从分母删除后声称任务完全恢复。

## 目录与运行输入

```text
Code/
├── campe/                 # 原协议核心、UAV、相机、无线及运行工具
├── checkpoints/           # 五个冻结权重，Git LFS
├── run_uav.py             # 当前基线入口
├── run_experiments.py     # 原论文六类实验的分片运行入口
├── run_stage.py           # 单类实验入口
├── requirements.txt
├── AGENTS.md
├── tests/                 # 本地测试与验证代码，不提交 Git
└── results/               # 本地参考与运行结果，不提交 Git
    ├── references/
    ├── uav/<运行标识>/
    ├── experiments/<运行标识>/
    ├── stage/<运行标识>/
    └── validation/<运行标识>/
```

`Code/` 保持独立 Git 仓库。历史资料位于上级目录的 `.local_archive/Code_cleanup_20261114_133434/`，不属于活动代码。结果、测试、缓存和本地归档均不纳入提交。

运行需要 `checkpoints/` 内五个既有权重；四艇 TD3 权重为当前默认输入，其余权重支持原论文骨干与尺度实验。使用 Git LFS 获取权重：

```bash
git lfs install
git lfs pull
```

入口只读使用冻结权重，缺失时停止，不自动训练或覆盖。

## 环境与运行

以下命令在 `Code/` 目录执行，统一使用已有 Conda `rlenv`。依赖见 [requirements.txt](requirements.txt)。正式运行需要可访问宿主机 GPU 的上下文，默认 CUDA 和 `high` 矩阵精度。

运行一次原协议＋UAV 旁路：

```bash
conda run --no-capture-output -n rlenv python run_uav.py --scenarios joint --seeds 0 --device cuda
```

运行正常、联合扰动及原协议对照：

```bash
conda run --no-capture-output -n rlenv python run_uav.py \
  --system both --scenarios source joint --seeds 0 1 2 --device cuda
```

`--system legacy` 只运行原协议；默认 `legacy_uav` 增加 UAV 旁路。`normal` 是 `source` 的别名。`--air-fault visual_occlusion` 或 `--air-fault rf_blackout` 只扰动空中系统。

小规模 CPU 调试可显式指定：

```bash
conda run --no-capture-output -n rlenv python run_uav.py --device cpu --max-steps 8 --seeds 0
```

输出默认写入 `results/uav/<运行标识>/`，包括配置与环境元数据、指标、平台轨迹和无线消息。`--output` 可指定 `results/` 内的独立目录。无线预算和随机流与原水下系统隔离，新增 UAV 不占用原水声或适配通信资源。

## 原论文实验

原论文实验函数和五个冻结权重保留，两个原论文实验入口使用 CUDA。六类实验为 `domain_shift`、`adaptation`、`safety_ablation`、`control_plane`、`robustness`、`sensitivity`。

```bash
conda run --no-capture-output -n rlenv python run_experiments.py \
  --mode full --stages adaptation control_plane --device cuda

conda run --no-capture-output -n rlenv python run_stage.py \
  --stage adaptation --seeds 0 1 2 --device cuda
```

省略 `--stages` 运行全部六类。完整模式的主要实验使用 seeds 0–9，敏感性实验使用 seeds 0–4；`--mode quick` 用于小规模运行。分片与并行度通过 `--shards-per-stage`、`--max-parallel` 指定，日志和分片都写入该次结果目录。

## 本地验证

按项目约定，测试代码和参考结果不随 Git 提交。重新克隆或换工作目录时，从项目本地资产独立部署 `tests/`，并部署以下参考目录到 `results/references/`：

| 参考目录 | 内容 |
|---|---|
| `legacy_aerial_before_cleanup/` | 清理前原协议/UAV 配对的逐步数组、指标和元数据 |
| `reference_before/` | Source Only、CTTA、CAMPE 三条历史轨迹及指标 |
| `baseline_220/` | 清理前220回合基础实验及历史比较报告 |
| `official/` | 原论文六张原始结果表 |

参考数据的来源记录在 `results/references/provenance.json`。运行和验证不依赖代码根目录中的历史压缩包。

```bash
conda run --no-capture-output -n rlenv python -m unittest discover \
  -s tests -p 'test_*.py' -v

conda run --no-capture-output -n rlenv python tests/validate_baseline.py \
  --suite all --device cuda
```

验证输出位于 `results/validation/<运行标识>/`，可通过 `--output` 指定新目录。单独执行使用 `--suite paired`、`regression` 或 `baseline`：

- 配对验证：正常和联合扰动各十个种子，两种模式共40回合；逐步观测、动作、状态、反馈及原非计时指标精确一致，并与清理前参考比较。
- 历史回归：三条代表轨迹沿用采集时的 `highest` 精度；其他正式实验和配对使用 `high`。
- 基础实验：重跑220回合，与清理前非计时结果精确比较；原历史归档误差另外报告，不调整既定阈值。

源码或配置改变后使用新输出目录。只有环境与源码指纹一致的运行才可续跑；参考缺失或检查未执行时不视为通过。
