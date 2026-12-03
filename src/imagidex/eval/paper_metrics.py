"""Score our checkpoints with the success criteria of DexTrack, ManipTrans and QuasiSim, next to our own.

Our criterion is per frame: a clip succeeds if wrist and object stay within 5 cm and the object within 0.8 rad on every
frame to the clip end (episodes stop at the first violation). The three papers instead average errors over the whole
clip and threshold the averages. So here no episode is stopped early ("too_far" is replaced by a never-firing term,
our own violation is still logged per frame); every clip plays to its end, sim and reference states are stored per
frame, and the averages are computed afterwards. Hand keypoints come from CPU forward kinematics of the stored states.

Criteria (all on per-clip averages, frames 0..N):
    DexTrack (ICLR 2025, Sec. 4.1)   T_err < 10 cm, R_err < 20 deg (40 deg), 0.5 E_wrist + 0.5 E_finger < 0.8 (1.2)
        E_wrist = mean(0.5 angle_wrist[rad] + 0.5 |dt_wrist|[m]); E_finger = mean(|dtheta|_1 / d)[rad]
    ManipTrans (CVPR 2025, Sec. 4.1) E_r < 30 deg, E_t < 3 cm, E_j < 8 cm, E_ft < 6 cm
    QuasiSim (ECCV 2024, Sec. 4.1)   R_err, T_err, MPJPE < 10 deg-10 cm-10 cm, 15-15-15 (third level not stated)
Differences to the papers, stated in the report: their hand keypoints are human (MANO) joints against robot joints; ours
are robot joints and fingertips against the retargeted robot reference. QuasiSim's R_err is 1 - q.q_hat; we use the angle.

    imagidex-paper-metrics wm  checkpoints/taco_l_s0_wm_policy.pt --dataset taco_l
    imagidex-paper-metrics ppo checkpoints/taco_l_s0_ppo.pt       --dataset taco_l
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import torch

from imagidex.envs import datasets, grasp_env
from imagidex.paths import OUTPUTS
from imagidex.scene import build_model

KEYPOINT_BODIES = ["r_wrist"] + [f"r_{f}_{p}" for f in ("thumb",) for p in ("proximal", "proximal_abd", "middle", "distal")] + [
    f"r_{f}_{p}" for f in ("index_finger", "middle_finger", "ring_finger", "pinky") for p in ("proximal", "proximal_abd", "middle", "distal")]
TIP_SITES = ["r_thumb_tip", "r_index_finger_tip", "r_middle_finger_tip", "r_ring_finger_tip", "r_pinky_tip"]


def rollout(args, act, original_too_far) -> dict[str, np.ndarray]:
    """Every clip from frame 0 to its end without early termination. Returns per frame sim and reference states
    (T, n, 34) as qpos [root pos, root quat, 20 joints, object pos, object quat], our violation flag and validity mask."""
    env = grasp_env.make_env(args)
    device = env.device
    cmd = env.command_manager.get_term(grasp_env.COMMAND)
    lib = cmd.library
    n = env.num_envs
    clip = torch.arange(n, device=device) % lib.num_clips
    assert (lib.clip_object[clip] == cmd.world_object).all()
    cmd.forced_frame[:] = lib.clip_start[clip]
    obs, _ = env.reset()
    T = int(lib.clip_len.max()) + 2
    sim = torch.zeros(T, n, 34, device=device)
    ref = torch.zeros(T, n, 34, device=device)
    viol = torch.zeros(T, n, dtype=torch.bool, device=device)
    valid = torch.zeros(T, n, dtype=torch.bool, device=device)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    for t in range(T):
        with torch.no_grad():
            obs, _, term, tout, _ = env.step(act(obs["policy"], obs["goal"]))
        was_alive = alive.clone()
        alive &= ~(term | tout)
        finished |= was_alive & tout
        s, r = cmd.state(), lib.ref(cmd.frame)
        sim[t] = s[:, :34]
        ref[t] = torch.cat([r.root_pos, r.root_quat, r.joint_pos, r.obj_pos, r.obj_quat], dim=-1)
        viol[t] = original_too_far(env)
        valid[t] = alive
        if not alive.any():
            break
    out = {"sim": sim.cpu().numpy(), "ref": ref.cpu().numpy(), "viol": viol.cpu().numpy(), "valid": valid.cpu().numpy(),
           "finished": finished.cpu().numpy(), "clip": clip.cpu().numpy(), "clip_len": lib.clip_len[clip].cpu().numpy(),
           "names": np.array(lib.names)}
    env.close()
    return out


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    d = np.abs((q1 * q2).sum(-1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def keypoints(m: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    """(K, 34) qpos -> (K, 26, 3): wrist and 20 finger body origins, then 5 fingertip sites."""
    data = mujoco.MjData(m)
    bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in KEYPOINT_BODIES]
    sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in TIP_SITES]
    assert min(bodies + sites) >= 0
    out = np.zeros((len(q), len(bodies) + len(sites), 3))
    for i, qi in enumerate(q):
        data.qpos[:] = qi
        mujoco.mj_kinematics(m, data)
        out[i, :len(bodies)] = data.xpos[bodies]
        out[i, len(bodies):] = data.site_xpos[sites]
    return out


def metrics(r: dict[str, np.ndarray], m: mujoco.MjModel) -> pd.DataFrame:
    sim, ref, valid = r["sim"], r["ref"], r["valid"]
    t_idx, e_idx = np.nonzero(valid)
    s, f = sim[t_idx, e_idx].astype(np.float64), ref[t_idx, e_idx].astype(np.float64)
    ks, kf = keypoints(m, s), keypoints(m, f)
    kerr = np.linalg.norm(ks - kf, axis=-1)
    per_frame = pd.DataFrame({
        "env": e_idx,
        "obj_t_m": np.linalg.norm(s[:, 27:30] - f[:, 27:30], axis=-1),
        "obj_r_deg": np.degrees(quat_angle(s[:, 30:34], f[:, 30:34])),
        "wrist_t_m": np.linalg.norm(s[:, 0:3] - f[:, 0:3], axis=-1),
        "wrist_r_rad": quat_angle(s[:, 3:7], f[:, 3:7]),
        "finger_rad": np.abs(s[:, 7:27] - f[:, 7:27]).mean(-1),
        "joint_cm": kerr[:, :21].mean(-1) * 100.0,
        "tip_cm": kerr[:, 21:].mean(-1) * 100.0,
        "viol": r["viol"][t_idx, e_idx],
    })
    df = per_frame.groupby("env").mean()
    df["frames"] = per_frame.groupby("env").size()
    env = df.index.to_numpy()
    df["reference"] = r["names"][r["clip"][env]]
    df["completed"] = r["finished"][env] & (df.frames.to_numpy() >= r["clip_len"][env] - 1)
    df["ours"] = df.completed & (per_frame.groupby("env").viol.sum() == 0)
    e_wrist = 0.5 * df.wrist_r_rad + 0.5 * df.wrist_t_m
    df["dextrack_hand"] = 0.5 * e_wrist + 0.5 * df.finger_rad
    df["dextrack_20"] = (df.obj_t_m < 0.10) & (df.obj_r_deg < 20) & (df.dextrack_hand < 0.8)
    df["dextrack_40"] = (df.obj_t_m < 0.10) & (df.obj_r_deg < 40) & (df.dextrack_hand < 1.2)
    df["maniptrans"] = (df.obj_r_deg < 30) & (df.obj_t_m < 0.03) & (df.joint_cm < 8) & (df.tip_cm < 6)
    df["maniptrans_obj"] = (df.obj_r_deg < 30) & (df.obj_t_m < 0.03)
    df["quasisim_10"] = (df.obj_r_deg < 10) & (df.obj_t_m < 0.10) & (df.joint_cm < 10)
    df["quasisim_15"] = (df.obj_r_deg < 15) & (df.obj_t_m < 0.15) & (df.joint_cm < 15)
    return df.drop(columns=["viol"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("auto", "wm", "ppo"))
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--dataset", default="taco_l", choices=datasets.NAMES)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--residual", action="store_true")
    a = ap.parse_args()
    from imagidex.eval.policy_eval import base_args, conditions
    d = datasets.load(a.dataset)
    from imagidex.eval.load import load_act
    act = load_act(a.kind, a.checkpoint, d, "cuda:0")
    args = conditions(base_args(d, a.repeats), d)["clean"]
    if a.residual:
        args = replace(args, residual_action=True)
    original = grasp_env.too_far
    grasp_env.too_far = lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    r = rollout(args, act, original)
    grasp_env.too_far = original
    first = d.train[0].object
    m = build_model(Path(d.object_dirs[first]), d.physics, table=True, moving_wrist=True)
    df = metrics(r, m)
    held = {Path(c.path).stem for c in d.held_out}
    df["split"] = np.where(df.reference.isin(held), "held out", "train")
    out = OUTPUTS / "paper_metrics"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.dataset}_{a.kind}_{a.checkpoint.stem}"
    df.to_csv(out / f"{stem}.csv")
    rates = ["ours", "dextrack_20", "dextrack_40", "maniptrans", "maniptrans_obj", "quasisim_10", "quasisim_15", "completed"]
    errors = ["obj_t_m", "obj_r_deg", "wrist_t_m", "wrist_r_rad", "finger_rad", "dextrack_hand", "joint_cm", "tip_cm"]
    pd.set_option("display.width", 250)
    print(f"== {stem}: clips per split", df.groupby("split").size().to_dict())
    print((df.groupby("split")[rates].mean() * 100).round(1).to_string())
    print(df.groupby("split")[errors].median().round(3).to_string())


if __name__ == "__main__":
    main()
