"""Evaluate a checkpoint on every reference of a dataset, training and held out.

Every clip plays from its first frame until it ends or fails. Success means it reached the end without a termination, so
the wrist and object stayed within the thresholds throughout. Tracking errors are reported alongside.

Conditions:
    clean      no observation, action or reset noise, no domain randomization, the training simulator
    noisy      training noise and randomization
    full       clean, on the full model: every collision part, full hulls, hand self collision, 50 CCD iterations
               (needs the undecimated object builds in data/taco/objects, which the data release does not include)

    imagidex-eval-policy logs/taco_m/ckpt_latest.pt --dataset taco_m --video <clip>
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import torch

from imagidex.envs import datasets
from imagidex.envs.grasp_env import COMMAND, GraspEnvArgs, make_env
from imagidex.envs.library import DT, load_clip
from imagidex.envs.rewards import sq_quat_err
from imagidex.paths import OUTPUTS
from imagidex.render import Camera, write_video
from imagidex.scene import build_model


def base_args(d: datasets.Dataset, repeats: int) -> GraspEnvArgs:
    """Every clip in `repeats` worlds holding its object, long enough episodes for the longest clip."""
    clips = d.train + d.held_out
    names = list(d.object_dirs)
    num_envs = repeats * len(clips)
    longest = max(len(load_clip(c.path)["joints"]) for c in clips) * DT
    return GraspEnvArgs(clips=clips, offset_clips=d.train, object_dirs=d.object_dirs, num_envs=num_envs, sampling_mode="start", record_transitions=False,
                        z_offset=d.z_offset, physics=d.physics, episode_length_s=longest + 2.0, hold_frames=0,  # success = tracked to the clip end
                        world_object=[names.index(clips[i % len(clips)].object) for i in range(num_envs)])


def full_object_dirs(d: datasets.Dataset) -> dict[str, str] | None:
    """Every object's undecimated build next to the eight-part one (data/taco/objects beside data/taco/sim_objects),
    or None when they are not there."""
    out = {name: str(Path(path).parent.parent / "objects" / name) for name, path in d.object_dirs.items()}
    return out if all(Path(p).is_dir() for p in out.values()) else None


def conditions(base: GraspEnvArgs, d: datasets.Dataset) -> dict[str, GraspEnvArgs]:
    clean = replace(base, obs_noise=False, reset_noise=False, domain_randomization=False, action_noise_std=0.0)
    out = {"clean": clean, "noisy": base}
    full_dirs = full_object_dirs(d)
    if full_dirs is not None:
        out["full"] = replace(clean, ccd_iterations=50, object_dirs=full_dirs,
                              physics=replace(d.physics, max_hull_verts=-1, merge_small_parts=False, self_collision=True))
    return out


class Video:
    """The reference next to the policy, for one env, on a CPU model of that env's object."""

    def __init__(self, args: GraspEnvArgs, env, cmd, index: int, clip: int):
        self.cmd, self.env, self.index = cmd, env, index
        name = args.clips[clip].object
        self.m = build_model(Path(args.object_dirs[name]), args.physics, table=True, moving_wrist=True)
        self.dp, self.dr = mujoco.MjData(self.m), mujoco.MjData(self.m)
        look = cmd.library.obj_pos[cmd.frame[index]].cpu().numpy() + [0.0, 0.0, 0.03]
        self.camera = Camera(self.m, look, distance=0.42, azimuth=120.0, elevation=-18.0, width=480, height=400)
        self.back = Camera(self.m, look, distance=0.42, azimuth=300.0, elevation=-18.0, width=480, height=400)
        self.frames: list[np.ndarray] = []

    def capture(self) -> None:
        cmd, i = self.cmd, self.index
        self.dp.qpos[:] = self.env.sim.data.qpos[i].cpu().numpy()
        r = cmd.library.ref(cmd.frame[i:i + 1])
        self.dr.qpos[:] = torch.cat([r.root_pos, r.root_quat, r.joint_pos, r.obj_pos, r.obj_quat], dim=-1)[0].cpu().numpy()
        mujoco.mj_kinematics(self.m, self.dp)
        mujoco.mj_kinematics(self.m, self.dr)
        self.frames.append(np.hstack([self.camera(self.dr), self.camera(self.dp), self.back(self.dp)]))


def evaluate(args: GraspEnvArgs, act, video_ids: list[str], out: Path) -> pd.DataFrame:
    """``act(policy obs, goal obs) -> action``; every clip starts at frame 0."""
    env = make_env(args)
    device = env.device
    cmd = env.command_manager.get_term(COMMAND)
    lib = cmd.library
    n = env.num_envs
    clip = torch.arange(n, device=device) % lib.num_clips
    assert (lib.clip_object[clip] == cmd.world_object).all()
    offset = torch.zeros(lib.num_clips, dtype=torch.long, device=device)
    included = torch.ones(lib.num_clips, dtype=torch.bool, device=device)
    cmd.forced_frame[:] = lib.clip_start[clip] + offset[clip]
    obs, _ = env.reset()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    sums = {k: torch.zeros(n, device=device) for k in ("object_mm", "root_mm", "joint_rad", "turn_deg")}
    counts = torch.zeros(n, device=device)
    videos = {i: Video(args, env, cmd, i, i) for i in range(lib.num_clips) if lib.names[i] in video_ids}
    for step in range(int(lib.clip_len.max()) + 2):
        for v in videos.values():
            if step % 2 == 0 and bool(alive[v.index]):
                v.capture()
        with torch.no_grad():
            obs, _, term, tout, _ = env.step(act(obs["policy"], obs["goal"]))
        # After a reset the state belongs to the next episode, so only envs still alive count.
        was_alive = alive.clone()
        alive &= ~(term | tout)
        finished |= was_alive & tout
        s, r = cmd.state(), lib.ref(cmd.frame)
        keep = alive.float()
        sums["object_mm"] += keep * (s[:, 27:30] - r.obj_pos).norm(dim=-1) * 1e3
        sums["root_mm"] += keep * (s[:, 0:3] - r.root_pos).norm(dim=-1) * 1e3
        sums["joint_rad"] += keep * (s[:, 7:27] - r.joint_pos).abs().mean(-1)
        sums["turn_deg"] += keep * torch.sqrt(sq_quat_err(s[:, 30:34], r.obj_quat) + 1e-10) * 180.0 / np.pi
        counts += keep
        if not alive.any():
            break
    rows = {"reference": [lib.names[int(i)] for i in clip], "object": [args.clips[int(i)].object for i in clip], "success": finished.cpu().numpy(),
            "steps": counts.cpu().numpy(), "completion": (counts / (lib.clip_len[clip] - offset[clip]).float()).clamp_max(1.0).cpu().numpy(),
            "start_frame": offset[clip].cpu().numpy(), "included": included[clip].cpu().numpy()}
    rows.update({k: (v / counts.clamp_min(1)).cpu().numpy() for k, v in sums.items()})
    for i, v in videos.items():
        write_video(v.frames, out / f"{lib.names[i]}.mp4", fps=25)
    env.close()
    return pd.DataFrame(rows)


def report(tables: list[pd.DataFrame], held_out: list[str]) -> None:
    df = pd.concat(tables)
    df = df[df.included]
    df["split"] = ["held out" if r in held_out else "train" for r in df.reference]
    numeric = ["success", "completion", "object_mm", "root_mm", "joint_rad", "turn_deg"]
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(df.groupby(["condition", "split"])[numeric].mean().round(3).to_string())
    print(df[df.condition == df.condition.iloc[0]].groupby(["split", "object"])[numeric].mean().round(3).to_string())


def main() -> None:
    from imagidex.eval.load import load_act

    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on every clip of a dataset under several conditions.")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--kind", default="auto", choices=("auto", "wm", "ppo"))
    ap.add_argument("--dataset", default="taco_m", choices=datasets.NAMES)
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--conditions", nargs="+", default=["clean", "noisy"])
    ap.add_argument("--repeats", type=int, default=8, help="envs per clip")
    ap.add_argument("--video", nargs="*", default=[])
    a = ap.parse_args()
    d = datasets.load(a.dataset, tuple(a.objects) if a.objects else None)
    act = load_act(a.kind, a.checkpoint, d, "cuda:0")
    out = OUTPUTS / "policy" / a.checkpoint.parent.name
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    all_conditions = conditions(base_args(d, a.repeats), d)
    for name in a.conditions:
        if name not in all_conditions:
            raise SystemExit(f"condition {name} is not available (have {list(all_conditions)})")
        df = evaluate(all_conditions[name], act, a.video if name == "clean" else [], out)
        df["condition"] = name
        tables.append(df)
        df.to_csv(out / f"{a.checkpoint.stem}_{name}.csv", index=False)
    report(tables, [Path(c.path).stem for c in d.held_out])


if __name__ == "__main__":
    main()
