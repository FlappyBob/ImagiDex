"""Roll out a checkpoint on every clip of a dataset (training and held out); per clip, success and jitter.

Clean condition (no observation/action/reset noise, no randomization), every clip from frame 0 with our per-frame
termination (wrist and object within 5 cm, object within 0.8 rad), as imagidex.eval.policy_eval. Per step it keeps the
policy action, the simulated qpos and the reference qpos. Per world it reports, over the frames it stayed alive:

    act_d1_finger, act_d1_wrist   RMS over steps and dims of a_t - a_{t-1} (policy units; fingers 0.5 rad, wrist 1 cm / 0.05 rad per unit)
    jnt_jerk_{sim,ref}            RMS of the second difference of the 20 finger joint angles, rad per step^2
    jnt_hf_{sim,ref}              RMS of the finger joint angles minus their 9-step (0.18 s) centred moving average, rad
    wrist_hf_{sim,ref}            the same for the wrist position, mm
    obj_hf_{sim,ref}              the same for the object position, mm
    jnt_flip_{sim,ref}            sign changes of finger joint velocity per joint per second, counting steps with |dq| > 2e-3 rad
The *_ref columns apply the same measure to the reference over the same frames, so sim / ref says how much shake the
policy adds. Also writes the mean power spectrum of finger joint velocity (1 s Hann windows) for sim and reference.

This is the evaluator behind the headline TACO-L numbers.

    imagidex-eval wm  checkpoints/taco_l_s0_wm_policy.pt --dataset taco_l --tag wm_s0
    imagidex-eval ppo checkpoints/taco_l_s0_ppo.pt       --dataset taco_l --tag ppo_s0
    imagidex-eval wm  logs/taco_m/ckpt_latest.pt --dataset taco_m --tag mine --ema 0.5   # test-time low-pass
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from imagidex.envs import datasets, grasp_env
from imagidex.paths import OUTPUTS

MA = 9  # moving-average window for the high-frequency residual
FLIP_EPS = 2e-3
SPEC_WIN = 50  # 1 s at 50 Hz


def rollout(args, act, ema: float) -> dict:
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
    sim = torch.zeros(T + 1, n, 34, device=device)
    ref = torch.zeros(T + 1, n, 34, device=device)
    acts = torch.zeros(T + 1, n, 26, device=device)
    valid = torch.zeros(T + 1, n, dtype=torch.bool, device=device)

    def snapshot(t):
        s, r = cmd.state(), lib.ref(cmd.frame)
        sim[t] = s[:, :34]
        ref[t] = torch.cat([r.root_pos, r.root_quat, r.joint_pos, r.obj_pos, r.obj_quat], dim=-1)

    snapshot(0)
    valid[0] = True
    alive = torch.ones(n, dtype=torch.bool, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    a_prev = None
    for t in range(1, T + 1):
        with torch.no_grad():
            a = act(obs["policy"], obs["goal"])
            if ema > 0 and a_prev is not None:
                a = ema * a_prev + (1.0 - ema) * a
            a_prev = a
            obs, _, term, tout, _ = env.step(a)
        acts[t] = a
        was_alive = alive.clone()
        alive &= ~(term | tout)
        finished |= was_alive & tout
        if ema > 0:
            a_prev = torch.where((term | tout)[:, None], torch.zeros_like(a), a_prev)
        snapshot(t)
        valid[t] = alive
        if not alive.any():
            T = t
            break
    out = dict(sim=sim[: T + 1], ref=ref[: T + 1], acts=acts[: T + 1], valid=valid[: T + 1], finished=finished, clip=clip,
               clip_len=lib.clip_len[clip], names=list(lib.names))
    env.close()
    return out


def masked_rms(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """x (T, n, d), m (T, n) -> (n,) RMS over valid steps and dims."""
    m = m.float()
    return torch.sqrt((x.pow(2).mean(-1) * m).sum(0) / m.sum(0).clamp_min(1))


def moving_avg_residual(x: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (T, n, d) -> x minus its centred MA-step moving average, and the mask of steps whose whole window is valid."""
    T, n, d = x.shape
    y = x.permute(1, 2, 0).reshape(n * d, 1, T)
    ma = F.avg_pool1d(y, MA, stride=1, padding=MA // 2, count_include_pad=False).reshape(n, d, T).permute(2, 0, 1)
    vf = v.float().T[:, None, :]
    full = F.avg_pool1d(vf, MA, stride=1, padding=MA // 2, count_include_pad=True)[:, 0, :].T > 1 - 1e-6
    return x - ma, full


def jitter(r: dict) -> dict[str, torch.Tensor]:
    v = r["valid"]
    out = {}
    a = r["acts"]
    va = v[1:] & v[:-1]
    va[0] = False  # the first action has no predecessor
    da = a[1:] - a[:-1]
    out["act_d1_finger"] = masked_rms(da[..., 6:], va)
    out["act_d1_wrist"] = masked_rms(da[..., :6], va)
    out["act_abs_finger"] = masked_rms(a[1:][..., 6:], v[1:])
    for src in ("sim", "ref"):
        x = r[src]
        q, w, o = x[..., 7:27], x[..., 0:3], x[..., 27:30]
        v2 = v[2:] & v[1:-1] & v[:-2]
        out[f"jnt_jerk_{src}"] = masked_rms(q[2:] - 2 * q[1:-1] + q[:-2], v2)
        res, full = moving_avg_residual(q, v)
        out[f"jnt_hf_{src}"] = masked_rms(res, full)
        res, full = moving_avg_residual(w, v)
        out[f"wrist_hf_{src}"] = masked_rms(res, full) * 1e3
        res, full = moving_avg_residual(o, v)
        out[f"obj_hf_{src}"] = masked_rms(res, full) * 1e3
        dq = q[1:] - q[:-1]
        big = (dq[1:].abs() > FLIP_EPS) & (dq[:-1].abs() > FLIP_EPS)
        flip = ((torch.sign(dq[1:]) != torch.sign(dq[:-1])) & big).float().mean(-1)
        m = v2.float()
        out[f"jnt_flip_{src}"] = (flip * m).sum(0) / m.sum(0).clamp_min(1) * 50.0
    return out


def spectrum(r: dict) -> dict[str, np.ndarray]:
    """Mean power spectrum of finger joint velocity over fully valid 1 s windows, for sim and reference."""
    v = r["valid"]
    res = {}
    for src in ("sim", "ref"):
        dq = (r[src][1:, :, 7:27] - r[src][:-1, :, 7:27]) * 50.0  # rad/s
        vv = (v[1:] & v[:-1]).float()
        T = dq.shape[0]
        if T < SPEC_WIN:
            return {}
        win = dq.unfold(0, SPEC_WIN, SPEC_WIN // 2)  # (W, n, 20, SPEC_WIN)
        ok = vv.unfold(0, SPEC_WIN, SPEC_WIN // 2).min(-1).values > 0.5  # (W, n)
        seg = win[ok]  # (k, 20, SPEC_WIN)
        seg = seg - seg.mean(-1, keepdim=True)
        p = torch.fft.rfft(seg * torch.hann_window(SPEC_WIN, device=seg.device), dim=-1).abs().pow(2).mean((0, 1))
        res[f"psd_{src}"] = p.cpu().numpy()
    res["freq_hz"] = np.fft.rfftfreq(SPEC_WIN, d=0.02)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("auto", "wm", "ppo"))
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", default="taco_l", choices=datasets.NAMES)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--condition", default="clean", choices=("clean", "noisy"))
    ap.add_argument("--ema", type=float, default=0.0, help="test-time action low-pass a <- ema a_prev + (1-ema) a")
    ap.add_argument("--residual", action="store_true", help="the policy was trained with residual actions (PPO --residual)")
    ap.add_argument("--save-states", action="store_true", help="keep per-step states for rendering (outputs/rollouts/<tag>.npz)")
    ap.add_argument("--policy-hidden", type=int, nargs="+", help="WM policy decoder/encoder sizes if not the default")
    a = ap.parse_args()
    t0 = time.time()
    from imagidex.eval.policy_eval import base_args, conditions
    d = datasets.load(a.dataset)
    from imagidex.eval.load import load_act
    act = load_act(a.kind, a.checkpoint, d, "cuda:0")
    args = conditions(base_args(d, a.repeats), d)[a.condition]
    if a.residual:
        args = replace(args, residual_action=True)
    r = rollout(args, act, a.ema)
    print(f"[INFO] rollout {time.time() - t0:.0f} s, {r['valid'].shape[0]} steps, {r['valid'].shape[1]} worlds", flush=True)
    j = jitter(r)
    env_clip = r["clip"].cpu().numpy()
    names = np.array(r["names"])
    df = pd.DataFrame({k: v.cpu().numpy() for k, v in j.items()})
    df.insert(0, "reference", names[env_clip])
    df.insert(1, "object", [args.clips[int(i)].object for i in env_clip])
    df.insert(2, "success", r["finished"].cpu().numpy())
    steps = r["valid"][1:].sum(0).cpu().numpy()
    df.insert(3, "steps", steps)
    df.insert(4, "completion", np.minimum(steps / np.maximum(r["clip_len"].cpu().numpy() - 1, 1), 1.0))
    held = {Path(c.path).stem for c in d.held_out}
    df.insert(2, "split", np.where(df.reference.isin(held), "held out", "train"))
    out = OUTPUTS / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.tag}.csv", index=False)
    spec = spectrum(r)
    np.savez(out / f"{a.tag}_spectrum.npz", **spec)
    if a.save_states:
        np.savez_compressed(out / f"{a.tag}_states.npz", sim=r["sim"].cpu().numpy(), ref=r["ref"].cpu().numpy(), acts=r["acts"].cpu().numpy(),
                            valid=r["valid"].cpu().numpy(), finished=r["finished"].cpu().numpy(), clip=env_clip, names=names,
                            objects=np.array([args.clips[int(i)].object for i in env_clip]),
                            object_dirs=np.array([args.object_dirs[args.clips[int(i)].object] for i in env_clip]))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["success", "completion", "act_d1_finger", "act_d1_wrist", "jnt_jerk_sim", "jnt_jerk_ref", "jnt_hf_sim", "jnt_hf_ref",
            "wrist_hf_sim", "wrist_hf_ref", "obj_hf_sim", "obj_hf_ref", "jnt_flip_sim", "jnt_flip_ref"]
    print(f"== {a.tag} ({a.kind} {a.checkpoint}, {a.condition}, ema {a.ema}); worlds per split", df.groupby("split").size().to_dict())
    print("mean:")
    print(df.groupby("split")[cols].mean().round(4).T.to_string())
    print("median:")
    print(df.groupby("split")[cols].median().round(4).T.to_string())
    if spec:
        f = spec["freq_hz"]
        hi = f >= 5.0
        print("finger joint velocity power above 5 Hz / total: sim %.3f ref %.3f" % (spec["psd_sim"][hi].sum() / spec["psd_sim"].sum(), spec["psd_ref"][hi].sum() / spec["psd_ref"].sum()))
        print("psd_sim/psd_ref by frequency:", " ".join(f"{fi:.0f}Hz:{s / max(rr, 1e-12):.1f}" for fi, s, rr in zip(f, spec["psd_sim"], spec["psd_ref"])))
    print(f"[INFO] total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
