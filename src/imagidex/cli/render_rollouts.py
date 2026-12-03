"""Render saved rollouts (imagidex-eval --save-states) side by side, one video per clip, at the full 50 Hz.

Panels left to right: reference, then each states file in the order given (e.g. WM, PPO), same camera. A panel's
border is green while that policy is alive and red once it has failed (its last state is held). Jitter of 10-25 Hz
aliases at 25 fps, so every control step is a video frame (--fps 50 plays in real time).

    imagidex-render outputs/rollouts/wm_s0_states.npz outputs/rollouts/ppo_s0_states.npz \
        --labels wm ppo --shard 0 --nshards 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from imagidex.envs import datasets
from imagidex.paths import OUTPUTS
from imagidex.render import Camera, write_video
from imagidex.scene import build_model


def border(img: np.ndarray, rgb, w: int = 4) -> np.ndarray:
    img = img.copy()
    img[:w], img[-w:], img[:, :w], img[:, -w:] = rgb, rgb, rgb, rgb
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("states", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--dataset", default="taco_l")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--clips", nargs="*", help="only these reference names")
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--width", type=int, default=360)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--out", type=Path, default=OUTPUTS / "rollouts" / "videos")
    a = ap.parse_args()
    labels = a.labels or [p.stem.replace("_states", "") for p in a.states]
    keys = ("sim", "ref", "valid", "finished", "clip", "names", "object_dirs")
    runs = []
    for p in a.states:  # an NpzFile decompresses on every access, so read each array once
        z = np.load(p, allow_pickle=True)
        runs.append({k: z[k] for k in keys})
    names = runs[0]["names"]
    n_clips = len(names)
    for r in runs[1:]:
        assert (r["names"] == names).all() and (r["clip"] == runs[0]["clip"]).all(), "states files must come from the same clip layout"
    clip = runs[0]["clip"]
    # World e < n_clips holds clip e (eval_rollouts: world i -> clip i % n_clips), so repeat 0 of every clip.
    assert (clip[:n_clips] == np.arange(n_clips)).all()
    todo = [c for c in range(n_clips) if c % a.nshards == a.shard and (not a.clips or str(names[c]) in a.clips)]
    physics = datasets.load(a.dataset).physics
    out = a.out / "_".join(labels)
    out.mkdir(parents=True, exist_ok=True)
    models: dict[str, tuple] = {}
    for c in todo:
        e = c
        path = out / f"{names[c]}.mp4"
        if path.exists():
            continue
        odir = str(runs[0]["object_dirs"][e])
        if odir not in models:
            m = build_model(Path(odir), physics, table=True, moving_wrist=True)
            models[odir] = (m, mujoco.MjData(m))
        m, data = models[odir]
        last = [int(np.nonzero(r["valid"][:, e])[0].max()) for r in runs]  # last alive step per policy
        done = [bool(r["finished"][e]) for r in runs]
        best = int(np.argmax(last))  # the reference is valid up to the longest-lived policy's last step
        T = last[best] + 1
        ref = runs[best]["ref"][:, e]
        look = ref[0, 27:30] + np.array([0.0, 0.0, 0.03])
        cam = Camera(m, look, distance=0.42, azimuth=120.0, elevation=-18.0, width=a.width, height=a.height)
        frames = []
        for t in range(T):
            data.qpos[:] = ref[t]
            mujoco.mj_kinematics(m, data)
            panels = [border(cam(data), (90, 90, 90))]
            for r, L, ok in zip(runs, last, done):
                data.qpos[:] = r["sim"][min(t, L), e]
                mujoco.mj_kinematics(m, data)
                alive = t <= L and (t < L or ok)
                panels.append(border(cam(data), (40, 200, 60) if alive else (220, 40, 40)))
            frames.append(np.hstack(panels))
        write_video(frames, path, fps=a.fps)
        print(f"{names[c]}: {T} frames, " + ", ".join(f"{lab} {'ok' if ok else 'fail@' + str(L)}" for lab, L, ok in zip(labels, last, done)), flush=True)


if __name__ == "__main__":
    main()
