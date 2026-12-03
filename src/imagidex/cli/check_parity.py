"""Do the imagined rollout's analytic functions see what the simulator sees? Run before long training.

Steps the environment with noise off, records through the replay buffer, then checks FK against the simulator's link
poses and recomputes reward, termination and observation from the stored rows. A frame or action misalignment shows up
here as a non-zero error. With --checkpoint the actions come from a policy, and it also reports the world model's error
along that policy, channel by channel.

    imagidex-check-parity --dataset taco_m [--checkpoint logs/<run>/ckpt_latest.pt]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from imagidex.envs import datasets
from imagidex.envs.grasp_env import COMMAND, GraspEnvArgs, make_env
from imagidex.hand import KEYPOINT_NAMES
from imagidex.policy.nets import Policy, PolicyCfg
from imagidex.world_model.heads import OBS_TERMS, analytic_observation
from imagidex.world_model.world_model import TERMINATION_THRESHOLDS, WorldModel, WorldModelCfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="taco_m", choices=datasets.NAMES)
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--checkpoint", type=Path)
    a = ap.parse_args()
    d = datasets.load(a.dataset, tuple(a.objects) if a.objects else None)
    env = make_env(GraspEnvArgs(clips=d.train, object_dirs=d.object_dirs, num_envs=a.num_envs, obs_noise=False, reset_noise=False, domain_randomization=False,
                                sampling_mode="uniform", replay_capacity=a.steps + 40, z_offset=d.z_offset, episode_length_s=d.episode_length_s, physics=d.physics))
    cmd = env.command_manager.get_term(COMMAND)
    heads, lib = cmd.heads, cmd.library
    buffer = env.recorder_manager.get_term("replay").buffer
    device = env.device
    print(f"worlds per object: {dict(zip(lib.object_names, torch.bincount(cmd.world_object).tolist(), strict=True))}")
    policy = None
    if a.checkpoint is not None:
        ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
        policy = Policy(PolicyCfg()).to(device)
        policy.load_state_dict(ck["policy"])
        wm = WorldModel(WorldModelCfg(), heads, device)
        wm.load_state_dict(ck["wm"])

    obs, _ = env.reset()
    peak_contacts, peak_constraints = 0, 0
    for _ in range(a.steps):
        with torch.no_grad():
            act = policy(obs["policy"], obs["goal"]) if policy is not None else 0.3 * torch.randn(env.num_envs, 26, device=device)
        obs, _, _, _, _ = env.step(act)
        peak_contacts = max(peak_contacts, int(env.sim.data.nacon[0]) if env.sim.data.nacon.dim() else 0)
        peak_constraints = max(peak_constraints, int(env.sim.data.nefc.max()))
    print(f"peak contacts over all worlds {peak_contacts} (capacity {env.cfg.sim.nconmax * a.num_envs}), peak constraint rows in one world {peak_constraints} (capacity {env.cfg.sim.njmax})")

    # FK against the simulator's link poses and velocities.
    robot = env.scene["robot"]
    names = [n for n in KEYPOINT_NAMES if not n.endswith("_tip")]
    ids = robot.find_bodies(names, preserve_order=True)[0]
    env.sim.forward()
    s = cmd.state()
    b = heads.robot_bodies(s)
    keep = torch.tensor([KEYPOINT_NAMES.index(n) for n in names], device=device)
    origins = env.scene.env_origins[:, None]
    print(f"FK: position {float((b['pos'][:, keep] - (robot.data.body_link_pos_w[:, ids] - origins)).norm(dim=-1).max()) * 1e3:.2e} mm, "
          f"linear velocity {float((b['lin_vel'][:, keep] - robot.data.body_link_lin_vel_w[:, ids]).norm(dim=-1).max()):.2e} m/s, "
          f"angular velocity {float((b['ang_vel'][:, keep] - robot.data.body_link_ang_vel_w[:, ids]).norm(dim=-1).max()):.2e} rad/s")

    # Observation: the newest frame of the manager's history against the analytic observation of the same state.
    analytic = analytic_observation(s, env.action_manager.action, env._context.read(), lib.default_joint_pos)
    start_flat, start, worst = 0, 0, 0.0
    for _, dim in OBS_TERMS:
        newest = obs["policy"][:, start_flat + 9 * dim : start_flat + 10 * dim]
        worst = max(worst, float((newest - analytic[:, start : start + dim]).abs().max()))
        start_flat += 10 * dim
        start += dim
    print(f"observation: largest difference, newest frame vs analytic: {worst:.2e}")

    # Rows: (s_t, a_t, r_{t+1}, done, frame_t) with s_{t+1} on the next row of the same episode.
    T = buffer.T
    ok = buffer.valid & ~buffer.terminal
    nxt = torch.roll(buffer.valid, -1, 1) & (torch.roll(buffer.ep_id, -1, 1) == buffer.ep_id)
    prv = torch.roll(buffer.valid, 1, 1) & (torch.roll(buffer.ep_id, 1, 1) == buffer.ep_id) & ~buffer.ep_start
    e, i = (ok & nxt & prv).nonzero(as_tuple=True)
    s1 = buffer.s[e, (i + 1) % T]
    act, prev = buffer.a[e, i], buffer.a[e, (i - 1) % T]
    ref = lib.reference_frame(buffer.frame[e, i])
    terms = heads.reward(s1, act, prev, ref)
    r = terms.pop("total")
    diff = (r - buffer.r[e, i]).abs()
    print(f"reward: {len(r)} rows, mean {float(buffer.r[e, i].mean()):.5f}, largest difference {float(diff.max()):.2e}")
    print("reward terms, mean per step:", {k: round(float(v.mean()), 5) for k, v in terms.items()})
    print(f"rows in the goal window {int(ref.goal_window.sum())}, in the hold {int(ref.in_hold.sum())}")
    pred = (heads.termination_features(s1, ref) > torch.tensor(TERMINATION_THRESHOLDS, device=device)).any(-1)
    print(f"termination: {int(buffer.done[e, i].sum())} labels, {int((pred != buffer.done[e, i].bool()).sum())} disagree")
    if policy is None:
        return
    w = buffer.sample_windows(2048, 8, buffer.window_mask(8))
    print("world model error along this policy, steps 1..8:", [round(float(x), 4) for x in wm.rollout_error(w.states, w.a_exec, w.xi)])
    with torch.no_grad():
        s_pred, s_one = w.states[0], None
        for j in range(8):
            s_pred = wm.step(s_pred, w.a_exec[j], w.xi)
            s_one = s_pred if j == 0 else s_one
        e1 = (wm.spec.error_vector(s_one, w.states[1]) ** 2).mean(0).sqrt()
        e8 = (wm.spec.error_vector(s_pred, w.states[8]) ** 2).mean(0).sqrt()
    print(f"{'channel':16s} {'scale':>8s} {'1-step rms':>11s} {'8-step rms':>11s}  (physical units)")
    start = 0
    channels = ("root pos", "root rot", "root lin vel", "root ang vel", "joint pos", "joint vel", "object pos", "object rot", "object lin vel", "object ang vel")
    for name, dim, scale in zip(channels, (3, 3, 3, 3, 20, 20, 3, 3, 3, 3), wm.cfg.state_spec.err_scale, strict=True):
        print(f"{name:16s} {scale:8.3f} {float(e1[start:start + dim].mean()) * scale:11.5f} {float(e8[start:start + dim].mean()) * scale:11.5f}")
        start += dim


if __name__ == "__main__":
    main()
