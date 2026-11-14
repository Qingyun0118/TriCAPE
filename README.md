# CAMPE 原论文协议＋UAV 基线

当前项目保留原论文 USV–AUV 环境和 CAMPE，在其上独立运行 UAV 飞行、视觉、海面感知与双向无线通信。UAV 观测仅记录，不进入控制器；水下初始化、观测、融合、通信调度、命令执行和捕获协议保持原实现。

活动系统仅有 `legacy` 与 `legacy_uav` 两种模式。此前的集中式三域环境、位置线索叠加、筛选脚本、报告和历史结果已迁往本地归档，后续信息融合以当前旁路基线另行扩展。开发约束见 [AGENTS.md](AGENTS.md)。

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
