"""Does the world model believe the policy survives where the simulator says it fails?

Runs a world-model checkpoint's policy in the clean training simulator and records every step. From recorded states
whose next ``--horizon`` steps are known (the episode runs on, or terminates, within them), it imagines the same
horizon through the world model with the same policy, closed loop, exactly as the policy update does. Per object it
reports the simulator's failure rate over the horizon against the world model's (1 - survival c_H), and how far the
imagined object drifts from the simulated one while the simulated episode is alive.

    imagidex-model-optimism logs/wm_taco_m/ckpt_latest.pt --dataset taco_m
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from imagidex.envs import datasets
from imagidex.envs.grasp_env import COMMAND, GraspEnvArgs, make_env
from imagidex.imagination.compiled import ImagRolloutStep
from imagidex.imagination.rollout import imagine
from imagidex.policy.nets import Policy, PolicyCfg
from imagidex.world_model.world_model import WorldModel, WorldModelCfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--wm", type=Path, help="take the world model from this checkpoint instead, to compare models on the same policy")
    ap.add_argument("--dataset", default="taco_m", choices=datasets.NAMES)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=400, help="simulator steps to record")
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--starts", type=int, default=8192)
    a = ap.parse_args()
    torch.manual_seed(0)  # the same starts for every world model under one policy
    d = datasets.load(a.dataset, None)
    env = make_env(GraspEnvArgs(clips=d.train, object_dirs=d.object_dirs, num_envs=a.num_envs, obs_noise=False, reset_noise=False, domain_randomization=False,
                                action_noise_std=0.0, replay_capacity=a.steps + 40, z_offset=d.z_offset, episode_length_s=d.episode_length_s, physics=d.physics))
    cmd = env.command_manager.get_term(COMMAND)
    lib, device = cmd.library, env.device
    buffer = env.recorder_manager.get_term("replay").buffer
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    pcfg = PolicyCfg()
    if (a.checkpoint.parent / "config.json").exists():  # low-pass action head (--action-ema)
        pcfg.action_ema = float(json.loads((a.checkpoint.parent / "config.json").read_text()).get("policy", {}).get("action_ema", 0.0))
    policy = Policy(pcfg).to(device)
    policy.load_state_dict(ck["policy"])
    wm_path = a.wm or a.checkpoint
    run_cfg = json.loads((wm_path.parent / "config.json").read_text()).get("world_model", {}) if (wm_path.parent / "config.json").exists() else {}
    wm_cfg = WorldModelCfg(**{k: (tuple(v) if k in ("hidden", "term_hidden") else v) for k, v in run_cfg.items()
                              if k in ("hidden", "ensemble", "disagree_coef", "obj_embed", "term_hidden") and v is not None})
    wm = WorldModel(wm_cfg, cmd.heads, device, descriptors=torch.unique(cmd.world_descriptor, dim=0))
    wm.load_state_dict((torch.load(a.wm, map_location=device, weights_only=False) if a.wm else ck)["wm"])

    obs, _ = env.reset()
    for _ in range(a.steps):
        with torch.no_grad():
            obs, _, _, _, _ = env.step(policy(obs["policy"], obs["goal"]))

    # Rows t with the simulator's outcome known for H steps: rows t..t+H-1 recorded in the same episode, or a
    # termination among them. Episodes that hit the clip end or the time limit inside the horizon are left out.
    H, T = a.horizon, buffer.T
    ok = buffer.valid & ~buffer.terminal
    fail_at = torch.full(ok.shape, -1, dtype=torch.long, device=device)
    known = torch.zeros_like(ok)
    alive = torch.ones_like(ok)
    for j in range(H):
        same = buffer._rolled(buffer.valid, j) & (buffer._rolled(buffer.ep_id, j) == buffer.ep_id) & ~buffer._rolled(buffer.terminal, j)
        alive &= same
        died = alive & buffer._rolled(buffer.done, j).bool()
        fail_at = torch.where(died & (fail_at < 0), torch.full_like(fail_at, j + 1), fail_at)
        alive &= ~buffer._rolled(buffer.done, j).bool()
        known |= died
    known |= alive  # survived all H steps
    dist_to_ptr = (buffer.ptr[:, None] - torch.arange(T, device=device)[None, :] - 1) % T
    ok &= known & (dist_to_ptr >= H) & (dist_to_ptr < T - 11)
    e, t = buffer._sample_from_mask(ok, a.starts)
    start = buffer.starts_at(e, t, 10)
    real_fail = fail_at[e, t]

    with torch.no_grad():
        ro = imagine(wm, policy, lib, start, H, 10, False, ImagRolloutStep(wm, policy, lib.default_joint_pos, compile_mode=None))
    imag_fail = 1.0 - ro.survival[-1]
    # Drift: imagined object position against the simulated one, at steps where the simulated episode is alive.
    drift = {}
    for k in (1, 8, 16, 32):
        if k > H:
            continue
        rows = (t + k) % T
        live = (real_fail < 0) | (real_fail > k)
        err = (ro.states[k, :, 27:30] - buffer.s[e, rows, 27:30]).norm(dim=-1) * 1e3
        drift[k] = torch.where(live, err, torch.full_like(err, float("nan")))

    obj = lib.clip_object[buffer.clip[e, t]]
    df = pd.DataFrame({"object": [lib.object_names[i] for i in obj.tolist()], "sim_fail": (real_fail > 0).float().cpu().numpy(),
                       "wm_fail": imag_fail.cpu().numpy(), **{f"drift_mm_{k}": v.cpu().numpy() for k, v in drift.items()}})
    pd.set_option("display.width", 200)
    table = df.groupby("object").agg(starts=("sim_fail", "size"), sim_fail=("sim_fail", "mean"), wm_fail=("wm_fail", "mean"),
                                     **{f"drift_mm_{k}": (f"drift_mm_{k}", "median") for k in drift})
    table.loc["all"] = [len(df), df.sim_fail.mean(), df.wm_fail.mean(), *[df[f"drift_mm_{k}"].median() for k in drift]]
    print(f"horizon {H}: failure within the horizon, simulator vs world model, and median imagined object drift (mm)")
    print(table.round(3).to_string())
    failing = df[df.sim_fail > 0]
    print(f"starts that fail in the simulator: {len(failing)}; world model failure on them {failing.wm_fail.mean():.3f}, "
          f"on the others {df[df.sim_fail == 0].wm_fail.mean():.3f}")


if __name__ == "__main__":
    main()
