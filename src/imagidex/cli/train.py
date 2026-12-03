"""Train the world model and policy on a dataset of references, one tracker for all of them.

    imagidex-train --run wm_taco_m --dataset taco_m --num-envs 1024 --iterations 40000 --stop-at 24000   # benchmark budget
    imagidex-train --run wm_taco_l --dataset taco_l --iterations 40000                                    # TACO-L headline
    imagidex-train --run wm_taco_m --dataset taco_m --resume logs/wm_taco_m/ckpt_latest.pt --iterations 40000 --stop-at 24000

Logs, tensorboard and checkpoints (ckpt_<it>.pt every 2000 iterations, ckpt_latest.pt) go to $IMAGIDEX_LOGS/<run>/
(default logs/<run>/). --iterations sets the length of the cosine learning-rate schedule; --stop-at ends the run earlier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from imagidex.envs import datasets
from imagidex.envs.grasp_env import GraspEnvArgs
from imagidex.envs.rewards import GraspRewardCfg
from imagidex.paths import LOGS
from imagidex.ppo import load_policy
from imagidex.training.loop import ScheduleCfg, TrainConfig, Trainer


def parser() -> argparse.ArgumentParser:
    """The command line of a world-model run."""
    ap = argparse.ArgumentParser(description="Train the world model and the tracking policy (imagined BPTT).")
    ap.add_argument("--run", default="debug")
    ap.add_argument("--dataset", default="taco_m", choices=datasets.NAMES, help="taco_m, taco_l or bench:<lib>")
    ap.add_argument("--objects", nargs="*", help="restrict the dataset to these tools")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=40_000)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--stop-at", type=int, help="stop at this iteration; the learning rate still follows --iterations")
    ap.add_argument("--helper-ppo", type=Path, help="rsl_rl PPO checkpoint that drives --helper-fraction of the worlds")
    ap.add_argument("--helper-fraction", type=float, default=0.25)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--no-compile", action="store_true", help="eager mode, for debugging: slower, no compile wait")
    ap.add_argument("--ensemble", type=int, default=1, help="dynamics ensemble size")
    ap.add_argument("--disagree", type=float, default=0.0, help="reward penalty per unit of ensemble disagreement in imagination")
    ap.add_argument("--obj-embed", type=int, default=0, help="learned per-object embedding size for the dynamics")
    ap.add_argument("--wm-hidden", type=int, nargs="+", help="dynamics MLP hidden sizes (default 2048 2048 2048)")
    ap.add_argument("--window", type=int, help="world-model training window k (default 8)")
    ap.add_argument("--horizon", type=int, help="imagination horizon H (default 32)")
    # Action smoothness options. All off by default.
    ap.add_argument("--action-rate", type=float, help="reward weight of ||a_t - a_{t-1}||^2 (default -0.05), simulator and imagination")
    ap.add_argument("--action-ema", type=float, default=0.0, help="low-pass action head a = ema a_prev + (1-ema) dec(...)")
    ap.add_argument("--lipschitz", type=float, default=0.0, help="observation-Lipschitz penalty coefficient (policy_trainer)")
    ap.add_argument("--lipschitz-scale", type=float, default=1.0, help="perturbation in units of the sensor-noise half-widths")
    return ap


def build_config(a: argparse.Namespace, d: datasets.Dataset) -> TrainConfig:
    """TrainConfig of a run from its parsed arguments and dataset."""
    reward = GraspRewardCfg(w_action_rate=a.action_rate) if a.action_rate is not None else None
    env = GraspEnvArgs(clips=d.train, object_dirs=d.object_dirs, num_envs=a.num_envs, domain_randomization=not a.no_dr, seed=a.seed,
                       z_offset=d.z_offset, episode_length_s=d.episode_length_s, physics=d.physics, reward=reward)
    cfg = TrainConfig(run_name=a.run, log_root=LOGS, seed=a.seed, env=env, resume=a.resume,
                      schedule=ScheduleCfg(total_iterations=a.iterations, max_hours=a.max_hours, stop_at=a.stop_at))
    wm = cfg.world_model
    wm.ensemble, wm.disagree_coef, wm.obj_embed = a.ensemble, a.disagree, a.obj_embed
    if a.wm_hidden:
        wm.hidden = tuple(a.wm_hidden)
    if a.window:
        cfg.wm_trainer.window = a.window
    if a.horizon:
        cfg.policy_trainer.horizon = a.horizon
    cfg.policy.action_ema = a.action_ema
    cfg.policy_trainer.lipschitz_coef, cfg.policy_trainer.lipschitz_scale = a.lipschitz, a.lipschitz_scale
    if a.no_compile:
        cfg.wm_trainer.compile = cfg.policy_trainer.compile = None
    return cfg


def main() -> None:
    a = parser().parse_args()
    d = datasets.load(a.dataset, tuple(a.objects) if a.objects else None)
    print(f"[INFO] {len(d.train)} training clips, {len(d.held_out)} held out, objects {list(d.object_dirs)}", flush=True)
    cfg = build_config(a, d)
    if torch.cuda.is_available():  # read by imagidex-bench-curve
        (LOGS / a.run).mkdir(parents=True, exist_ok=True)
        with open(LOGS / a.run / "gpu.txt", "a") as f:
            f.write(torch.cuda.get_device_name(0) + "\n")
    helper = load_policy(a.helper_ppo, d, cfg.device) if a.helper_ppo else None
    Trainer(cfg, helper, a.helper_fraction if helper else 0.0).run()


if __name__ == "__main__":
    main()
