"""Train and evaluate the isolated UAV active-sensing topology protocol.

Examples (from Code/):
  python run_topology.py --stage smoke --device cpu --max-steps 12
  python run_topology.py --stage all --device cuda
  python run_topology.py --stage evaluate --checkpoints <three best.pt paths>
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from campe.config import DomainConfig, SimConfig
from campe.experiment import _capture_profiles, checkpoint_path
from campe.policy import AdaptiveController
from campe.runtime import create_run_directory, frozen_checkpoints, resolve_device, runtime_metadata, sha256, write_json
from campe.topology_environment import TopologyConfig, TopologyEnv
from campe.topology_network import FaultSpec
from campe.topology_policy import FixedTopology, HeuristicTopology, PPOTopology, RandomTopology
from campe.topology_report import analyze_episode, plot_episode, summarize_runs


FAMILIES = ("random_loss", "burst_loss", "single_link", "multi_link", "node_failure", "snr_drop")
METHODS = ("fixed", "random", "heuristic", "learning")
VALIDATION_SEEDS = tuple(range(20_000, 20_004))


def make_policy(method, seed, device, checkpoint=None):
    if method == "learning":
        return PPOTopology.load(checkpoint, device=str(device)) if checkpoint else PPOTopology(seed, str(device))
    return {"fixed": FixedTopology, "random": RandomTopology, "heuristic": HeuristicTopology}[method](seed)


def reward_from_env(env, previous_edges):
    now = env.step_id * env.cfg.dt
    timely = ((now - env.uplink_sample <= 2) & (now - env.downlink_sample <= 2)).mean()
    edits = len(set(previous_edges).symmetric_difference(env.selected_edges))
    return float(2 * timely - min(float(env.aoi.mean()) / 5, 2) - env._step_per
                 - .05 * edits + .5 * env._geometry()["score"])


def run_case(root, cfg, fault, method, uav_mode, seed, device, policy=None,
             training=False, visual_fusion=True, record=True):
    policy = policy or make_policy(method, seed, device)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    env = TopologyEnv(cfg, policy, fault, uav_mode, seed,
                      TopologyConfig(visual_fusion=visual_fusion), record=record)
    env.training = training
    controller = AdaptiveController(cfg, "campe", checkpoint_path(root, "td3", 4),
                                    seed=seed, device=str(device))
    observation, info = env.observe(DomainConfig()), env.control_info()
    pending, rewards, transitions = None, [], []
    episode_rewards = []
    started = time.perf_counter()
    while env.step_id < cfg.max_steps:
        action = controller.act(observation, info)
        previous_edges = list(env.selected_edges)
        nxt, _, done, next_info = env.step(action, DomainConfig(), "full_mpc",
                                         controller.drift_score, controller.learning_active)
        # The feedback command is acknowledged in arrived telemetry; a command
        # merely generated at the USV cannot masquerade as an executed action.
        transition = env.feedback_transition(nxt)
        if transition is not None:
            controller.feedback(*transition, next_info)
        value = reward_from_env(env, previous_edges)
        episode_rewards.append(value)
        current = env._policy_record
        if training and current is not pending:
            if pending is not None:
                transitions.append({**pending, "reward": float(np.mean(rewards)),
                                    "done": False, "next_value": current["value"]})
            pending, rewards = current, []
        rewards.append(value)
        observation, info = nxt, next_info
        if done:
            break
    if training and pending is not None:
        transitions.append({**pending, "reward": float(np.mean(rewards)), "done": True, "next_value": 0.0})
    metrics = {**env.summary(), **_capture_profiles(env, "source"),
               "method": method, "uav_mode": uav_mode, "fault_family": fault.family,
               "level": fault.level, "test_seed": seed,
               "elapsed_s": time.perf_counter() - started, "physical_steps": env.step_id,
               "mean_training_reward": float(np.mean(episode_rewards)),
               "adaptation_feedback_epochs": controller.step_id,
               "visual_fusion": visual_fusion}
    trace, events = (env.trace_frame(), env.events_frame()) if record else (pd.DataFrame(), pd.DataFrame())
    if record:
        fault_end = None
        if fault.family == "single_link":
            fault_end = fault.start + (30, 60, 105)[fault.level - 1]
        metrics.update(analyze_episode(trace, events, fault_start=fault.start, fault_end=fault_end))
    return metrics, trace, events, transitions


def save_episode(directory, metrics, trace, events, figures):
    directory.mkdir(parents=True, exist_ok=True)
    trace.to_csv(directory / "trace.csv", index=False)
    # Keep list-valued routing evidence readable and parseable in CSV.
    event_copy = events.copy()
    for column in event_copy.columns:
        if event_copy[column].map(lambda x: isinstance(x, (list, tuple, dict, np.ndarray))).any():
            event_copy[column] = event_copy[column].map(
                lambda x: json.dumps(x.tolist() if isinstance(x, np.ndarray) else x,
                                     default=lambda value: value.item() if isinstance(value, np.generic) else str(value))
                if isinstance(x, (list, tuple, dict, np.ndarray)) else x)
    event_copy.to_csv(directory / "events.csv", index=False)
    write_json(directory / "metrics.json", metrics)
    if figures:
        plot_episode(trace, events, metrics, directory)


def validate_policy(root, cfg, policy, device):
    # A held-out, balanced rotation; each checkpoint sees the identical schedule.
    scores = []
    for index, family in enumerate(("none",) + FAMILIES):
        for mode in ("follow", "active"):
            for seed in VALIDATION_SEEDS:
                level = 1 + ((index + seed) % 3)
                row, _, _, _ = run_case(root, cfg, FaultSpec(family=family, level=level),
                                         "learning", mode, seed, device, policy=policy, record=False)
                scores.append(row["mean_training_reward"])
    return float(np.mean(scores))


def train(root, output, cfg, device, args):
    checkpoints = []
    for training_seed in args.training_seeds:
        directory = output / "training" / f"seed{training_seed}"
        directory.mkdir(parents=True, exist_ok=True)
        policy = PPOTopology(training_seed, str(device))
        rng = np.random.default_rng(np.random.SeedSequence([training_seed, 0x54524149]))
        steps, episode, next_validation, best = 0, 0, args.validation_interval, -np.inf
        buffer, history = [], []
        # Cyclic shuffled blocks balance both aerial modes and all 19 conditions.
        conditions = [("none", 1, mode) for mode in ("follow", "active")]
        conditions += [(family, level, mode) for family in FAMILIES for level in (1, 2, 3)
                       for mode in ("follow", "active")]
        order = []
        while steps < args.training_steps:
            if not order:
                order = rng.permutation(len(conditions)).tolist()
            family, level, mode = conditions[order.pop()]
            count = min(cfg.max_steps, args.training_steps - steps)
            episode_cfg = replace(cfg, max_steps=count)
            seed = 1_000_000 + training_seed * 100_000 + episode
            fault = FaultSpec(family=family, level=level, start=float(rng.uniform(30, 60)))
            row, _, _, transitions = run_case(root, episode_cfg, fault, "learning", mode, seed,
                                               device, policy, training=True, record=False)
            buffer.extend(transitions)
            steps += count
            episode += 1
            log = {"steps": steps, "episode": episode, "family": family, "level": level,
                   "uav_mode": mode, "reward": row["mean_training_reward"]}
            if len(buffer) >= 1024 or steps == args.training_steps:
                log.update(policy.update(buffer))
                buffer = []
            history.append(log)
            pd.DataFrame(history).to_csv(directory / "learning_curve.csv", index=False)
            write_json(output / "progress.json", {"stage": "training", "training_seed": training_seed,
                       "physical_steps": steps, "target_steps": args.training_steps,
                       "episode": episode, "training_seeds": args.training_seeds})
            if steps >= next_validation or steps == args.training_steps:
                score = validate_policy(root, cfg, policy, device)
                log["validation_reward"] = score
                metadata = {"training_seed": training_seed, "training_steps": steps,
                            "requested_training_steps": args.training_steps,
                            "validation_reward": score, "validation_seeds": VALIDATION_SEEDS,
                            "source_hashes": runtime_metadata(root, device)["source_hashes"]}
                policy.save(directory / "latest.pt", metadata)
                if score > best:
                    best = score
                    policy.save(directory / "best.pt", metadata)
                next_validation += args.validation_interval
                print(f"[train seed={training_seed}] steps={steps}/{args.training_steps} validation={score:.4f}", flush=True)
            elif episode % 10 == 0:
                policy.save(directory / "latest.pt", {"training_seed": training_seed, "training_steps": steps})
                print(f"[train seed={training_seed}] steps={steps}/{args.training_steps}", flush=True)
        pd.DataFrame(history).to_csv(directory / "learning_curve.csv", index=False)
        checkpoints.append(directory / "best.pt")
    return checkpoints


def evaluate(root, output, cfg, device, args, checkpoints, smoke=False):
    rows = []
    if not smoke and "learning" in args.methods:
        identities = [int(PPOTopology.load(path, str(device)).metadata["training_seed"])
                      for path in checkpoints]
        if len(identities) != len(set(identities)):
            raise ValueError("each learning checkpoint must have a distinct training_seed")
    conditions = [("none", 1)] + [(f, level) for f in args.faults for level in args.levels]
    if not smoke:
        conditions.append(("staircase", 1))
    for family, level in conditions:
        for mode in ("follow", "active"):
            for method in args.methods:
                variants = checkpoints if method == "learning" else [None]
                if smoke and method == "learning" and not variants:
                    variants = [None]
                if method == "learning" and not variants:
                    raise ValueError("Learning-Based evaluation requires trained --checkpoints")
                for checkpoint in variants:
                    training_seed = -1
                    if method == "learning" and checkpoint:
                        training_seed = int(PPOTopology.load(checkpoint, str(device)).metadata["training_seed"])
                    seeds = args.test_seeds if family != "staircase" else [0]
                    for seed in seeds:
                        suffix = f"{family}_l{level}_{mode}_{method}_train{training_seed}_test{seed}"
                        directory = output / "episodes" / suffix
                        metric_path = directory / "metrics.json"
                        figures = args.figures == "all" or (args.figures == "representative" and seed == 0)
                        required = [directory / name for name in ("metrics.json", "trace.csv", "events.csv")]
                        if figures:
                            required += [directory / name for name in ("episode_timeline.png", "episode_timeline.pdf",
                                                                       "topology_snapshots.png", "topology_snapshots.pdf")]
                        if all(path.exists() for path in required):
                            row = json.loads(metric_path.read_text())
                        else:
                            policy = make_policy(method, seed, device, checkpoint)
                            fault = FaultSpec(family=family, level=level,
                                              start=2.0 if smoke else 45.0,
                                              duration=cfg.max_steps * cfg.dt)
                            row, trace, events, _ = run_case(root, cfg, fault, method, mode, seed, device, policy)
                            row.update(training_seed=training_seed,
                                       checkpoint_sha256=sha256(checkpoint) if checkpoint else None,
                                       evaluation_kind="smoke_untrained" if smoke else "formal",
                                       experiment_role="staircase" if family == "staircase" else "main")
                            save_episode(directory, row, trace, events, figures=figures)
                        rows.append(row)
                        if len(rows) % 30 == 0:
                            pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
                        write_json(output / "progress.json", {"stage": "evaluation", "episodes_completed": len(rows),
                                   "last_episode": suffix})
                        print(f"[evaluate {len(rows)}] {suffix}: connectivity={row.get('connectivity_ratio', 'n/a')}", flush=True)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    summarize_runs(pd.DataFrame(rows), output)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate", "all", "report"), default="all")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--training-steps", type=int, default=1_000_000)
    parser.add_argument("--training-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--test-seeds", nargs="+", type=int, default=list(range(30)))
    parser.add_argument("--validation-interval", type=int, default=20_000)
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--faults", choices=FAMILIES, nargs="+", default=list(FAMILIES))
    parser.add_argument("--levels", type=int, choices=(1, 2, 3), nargs="+", default=[1, 2, 3])
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--figures", choices=("all", "representative", "none"), default="representative")
    args = parser.parse_args()
    if args.training_steps < 1 or args.validation_interval < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("training steps, validation interval and max steps must be positive")
    if any(seed < 0 for seed in args.training_seeds + args.test_seeds):
        parser.error("seeds must be nonnegative")
    if set(args.test_seeds) & set(VALIDATION_SEEDS) or any(seed >= 1_000_000 for seed in args.test_seeds):
        parser.error("test seeds overlap reserved training/validation ranges")
    if args.stage not in {"smoke", "report"} and args.device != "cuda":
        parser.error("formal training/evaluation requires CUDA; CPU is only for --stage smoke")
    root = args.root.resolve()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    output = create_run_directory(root, "topology", args.output)
    if args.stage == "report":
        summarize_runs(pd.read_csv(output / "metrics.csv"), output)
        return
    before = frozen_checkpoints(root)
    cfg = replace(SimConfig(), max_steps=args.max_steps or (12 if args.stage == "smoke" else 300))
    metadata = {"runtime": runtime_metadata(root, device), "config": asdict(cfg),
                "protocol": asdict(TopologyConfig()), "arguments": vars(args),
                "validation_seeds": VALIDATION_SEEDS, "frozen_weights_before": before}
    # Round-trip paths consistently before fingerprinting/resuming a run.
    metadata = json.loads(json.dumps(metadata, default=str))
    meta_path = output / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise RuntimeError("source/runtime/configuration changed; choose a new output directory")
    write_json(meta_path, metadata)
    write_json(output / "run_status.json", {"status": "running", "stage": args.stage})
    try:
        checkpoints = args.checkpoints
        if args.stage in {"train", "all"}:
            checkpoints = train(root, output, cfg, device, args)
        rows = []
        if args.stage in {"evaluate", "all", "smoke"}:
            rows = evaluate(root, output, cfg, device, args, checkpoints, args.stage == "smoke")
        if frozen_checkpoints(root) != before:
            raise RuntimeError("a frozen backbone checkpoint changed")
        write_json(output / "run_status.json", {"status": "complete", "stage": args.stage,
                   "episodes": len(rows), "checkpoints": [str(p) for p in checkpoints],
                   "main_episodes": sum(row.get("experiment_role") == "main" for row in rows),
                   "staircase_episodes": sum(row.get("experiment_role") == "staircase" for row in rows),
                   "frozen_weights_unchanged": True})
    except BaseException as error:
        write_json(output / "run_status.json", {"status": "failed", "stage": args.stage,
                                                "error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    main()
