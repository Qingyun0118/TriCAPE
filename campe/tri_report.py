"""Seed-paired stage gates and factual Chinese reports for tri-domain runs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .runtime import write_json
from .tri_config import SCENARIOS


def paired_interval(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return {"n": n, "mean": float(values.mean()) if n else None, "ci_low": None, "ci_high": None}
    mean = float(np.mean(values))
    radius = float(stats.t.ppf(.975, n - 1) * stats.sem(values))
    return {"n": n, "mean": mean, "ci_low": mean - radius, "ci_high": mean + radius}


def evaluate_g0(table):
    required_seeds = set(range(1000, 1020))
    required_scenarios = set(SCENARIOS)
    data = table[table.config.isin(["C0", "Oracle"])]
    expected = {(c, s, n) for c in ("C0", "Oracle") for s in required_scenarios for n in required_seeds}
    observed = set(zip(data.config, data.scenario, data.seed))
    full = (observed == expected and len(data) == len(expected) and bool((data.steps == 300).all()))
    if not full:
        return {"gate": "G0", "status": "not_assessed", "reason": "Requires C0/Oracle × 13 scenarios × development seeds 1000–1019 × 300 steps", "completed": len(data), "required": len(expected)}
    pivot = data.pivot(index=["seed", "scenario"], columns="config", values="mean_score")
    differences = pivot.Oracle - pivot.C0
    # Average all thirteen equally for each paired seed before estimating CI.
    pooled = paired_interval(differences.groupby("seed").mean().to_numpy())
    per_scenario = {scenario: paired_interval(differences.xs(scenario, level="scenario").to_numpy())
                    for scenario in SCENARIOS}
    improved = [s for s in [f"S{i}" for i in range(1, 9)] if per_scenario[s]["mean"] > .02]
    passed = pooled["mean"] >= .03 and pooled["ci_low"] > 0 and len(improved) >= 5
    return {"gate": "G0", "status": "passed" if passed else "failed", "pooled_oracle_minus_c0": pooled,
            "scenarios_over_0.02": improved, "required_scenarios": 5, "per_scenario": per_scenario,
            "decision": "Proceed to P1" if passed else "Stop at P0; information has not been established as the bottleneck"}


def write_report(output: Path, table: pd.DataFrame, metadata: dict):
    output = Path(output)
    table.to_csv(output / "metrics.csv", index=False)
    numeric = [k for k in ("capture_success_medium", "mean_score", "target_rmse", "nees_in95", "loss_time",
                           "current_err", "adapt_time", "false_update_rate", "control_bytes", "evidence_bytes") if k in table]
    main = table.groupby(["config", "scenario"], sort=False)[numeric].mean().reset_index()
    main.to_csv(output / "main_table.csv", index=False)
    gate = evaluate_g0(table)
    write_json(output / "stage_gate.json", gate)
    differences = []
    for scenario, subset in table.groupby("scenario"):
        panel = subset.pivot(index="seed", columns="config", values="mean_score")
        if {"C0", "Oracle"}.issubset(panel.columns):
            differences.append({"scenario": scenario, **paired_interval((panel.Oracle - panel.C0).dropna())})
    pd.DataFrame(differences).to_csv(output / "paired_differences.csv", index=False)
    negative = main[main.scenario == "S10"]
    negative.to_csv(output / "negative_controls.csv", index=False)
    lines = ["# 三域协同进化：P0 阶段报告", "",
             f"运行阶段：{metadata['stage']}；设备：{metadata['runtime']['device']}；精度：high。",
             f"完成 {len(table)} 回合，{len(table.scenario.unique())} 个场景实例；种子：{metadata['seeds']}。", "",
             "本阶段实施 C0（因果二域）、C1（独立 UAV 旁路）与显式 Oracle。融合与映射在线学习尚未进入本阶段；",
             "轨迹中的初始源健康度与固定 κ̂ 不代表已实现可靠性演化。", "",
             f"G0 判定：**{gate['status']}**。"]
    if gate["status"] == "not_assessed":
        lines += [gate["reason"], "冒烟或子矩阵结果只能证明执行流程，不能作为阶段门槛通过证据。"]
    else:
        pooled = gate["pooled_oracle_minus_c0"]
        lines += [f"按种子配对、13 场景等权的 Oracle − C0 mean_score：{pooled['mean']:.6f}，",
                  f"Student t 95% CI [{pooled['ci_low']:.6f}, {pooled['ci_high']:.6f}]。",
                  f"S1–S8 中差值 > 0.02：{len(gate['scenarios_over_0.02'])}/8（要求至少 5）。"]
        if gate["status"] == "failed":
            lines += ["G0 未通过，依规格停在 P0。尚不能确认信息是任务瓶颈；未进入 P1、Freeze 或正式测试。"]
    lines += ["", "感知层与任务层分别列于 main_table.csv；感知误差降低不能代替任务收益结论。",
              "主假设 H1/H2 及 Holm 校正仅在冻结后的完整主矩阵检验，本阶段不作主假设主张。",
              "", "## 实现与偏差", "",
              "基线文件保持原样；policy.py 仅加三个默认无效钩子，独立入口不扩展 run_episode 的模式。",
              "水声包在传播、处理与 AoI 抖动延迟之后进入缓存；原父类的即时本艇位置和推进速度语义保留。",
              "S7 的 4 m 偏置方向固定为 x 正方向；布尔故障精确按区间切换，连续阶跃采用 3 s 斜坡。",
              "阶段性尚未交付项：P1–P4 的融合、需求联合规划、冻结和测试矩阵，须以前序门槛通过为前提。", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    _figures(output, table)
    return gate


def _figures(output, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pivot = table.pivot_table(index="scenario", columns="config", values="mean_score")
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    raster = ax.imshow(pivot.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set(xticks=range(len(pivot.columns)), xticklabels=pivot.columns,
           yticks=range(len(pivot.index)), yticklabels=pivot.index, title="True mean task score (P0)")
    fig.colorbar(raster, ax=ax)
    fig.savefig(output / "scenario_heatmap.png", dpi=150)
    plt.close(fig)
    for scenario in ("S1", "S2", "S4"):
        paths = sorted((output / "episodes").glob(f"{scenario}_seed1000_*/trajectory.npz"))
        if not paths:
            continue
        fig, axes = plt.subplots(5, 1, figsize=(9, 9), sharex=True, layout="constrained")
        for path in paths:
            name = path.parent.name.rsplit("_", 1)[1]
            with np.load(path, allow_pickle=False) as trace:
                t = trace["time"]
                axes[0].plot(t, np.linalg.norm(trace["target_estimate"] - trace["target_true"], axis=1), label=name)
                axes[1].plot(t, trace["kappa_hat"], label=name)
                axes[2].plot(t, trace["trust"].mean(axis=1), label=name)
                axes[3].plot(t, trace["rate_multiplier"], label=name)
                axes[4].plot(t, trace["score_true"], label=name)
        for axis, label in zip(axes, ("Target error (m)", "Fixed kappa (P0)", "Initial trust (P0)", "Evidence gate", "True score")):
            axis.set_ylabel(label)
            axis.grid(alpha=.2)
        axes[0].legend()
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(output / f"{scenario}_seed1000_timecourse.png", dpi=150)
        plt.close(fig)
