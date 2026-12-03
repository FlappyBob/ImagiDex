"""Reference quality check for a bench library: which clips the hand cannot follow even without a policy.

Two passes, both over every clip of the library (train and held out). Nothing is dropped: flagged clips stay in training
and evaluation, and are listed in runs/bench/<lib>/qc/flagged.md.

    kinematic (CPU)  the reference posed frame by frame on the MuJoCo scene (25 Hz), no physics:
        pen_obj_mm     deepest hand-object penetration
        pen_table_mm   deepest hand-table penetration (libraries on the table only)
        float_frac     fraction of frames with the object away from its support and no hand within 1 cm of it
                       (table libraries: object centre 1 cm above its first-frame height; in-air libraries: always)
        limit_rad      largest finger joint excursion beyond the MJCF joint range
    replay (GPU)     open loop in the training simulator: the residual action space with a zero action, i.e. the wrist
                     is driven to the reference pose and the fingers to the reference angles every step, under our
                     per-frame termination (wrist / object 5 cm, object 0.8 rad). replay_success = tracked to the end.

    imagidex-qc kinematic taco_m --workers 8
    imagidex-qc replay taco_m
    imagidex-qc report taco_m

On the released TACO libraries every clip is flagged: the retargeted hand sits 10-20 mm into the table in most clips
(table height convention of the retargeting) and open-loop replay never reaches the clip end, which is expected, since
replay tests whether the reference alone is executable, not a policy. The flags are reported, not acted on.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from imagidex.bench.libs import DATA, LIBS, read
from imagidex.paths import RUNS

OUT = RUNS / "bench"
# Flag thresholds (a clip is listed when any is exceeded).
FLAGS = {"pen_obj_mm": 10.0, "pen_table_mm": 10.0, "float_frac": 0.05, "limit_rad": 0.05}
STRIDE = 2  # every 2nd frame of the 50 Hz library, 25 Hz


def kinematic_one(job: tuple) -> dict:
    import json

    from imagidex.envs.library import load_clip
    from imagidex.scene import GROUPS, PhysicsCfg, Scene, build_model
    row, z_offset, lifted = job
    names = json.loads((DATA / "references/index.json").read_text())["joint_names"]
    m = build_model(DATA / row["object_dir"], PhysicsCfg(merge_small_parts=False), table=True, moving_wrist=True)
    s = Scene(m, names)
    lo, hi = m.jnt_range[[m.joint(n).id for n in names]].T
    r = load_clip(str(DATA / row["reference"]))
    lift = np.array([0.0, 0.0, z_offset])
    support_z = r["object_pos"][0, 2]
    pen_obj = pen_table = limit = 0.0
    floating = n = 0
    obj_part = table_part = ""
    for t in range(0, len(r["joints"]), STRIDE):
        s.set_wrist(r["wrist_pos"][t] + lift, r["wrist_quat"][t])
        s.set_joints(r["joints"][t])
        s.set_object(r["object_pos"][t] + lift, r["object_quat"][t])
        q = s.query(margin=0.02)
        gap = float(np.min(q["dist"]))
        if -gap > pen_obj:
            pen_obj, obj_part = -gap, GROUPS[int(np.argmin(q["dist"]))]
        if not lifted and -float(np.min(q["table"])) > pen_table:
            pen_table, table_part = -float(np.min(q["table"])), GROUPS[int(np.argmin(q["table"]))]
        away = True if lifted else r["object_pos"][t, 2] > support_z + 0.01
        floating += int(away and gap > 0.01)
        limit = max(limit, float(np.max(np.maximum(lo - r["joints"][t], r["joints"][t] - hi))))
        n += 1
    return {"clip": row["clip"], "pen_obj_mm": pen_obj * 1e3, "pen_obj_part": obj_part, "pen_table_mm": pen_table * 1e3,
            "pen_table_part": table_part, "float_frac": floating / max(n, 1), "limit_rad": max(limit, 0.0), "qc_frames": n}


def kinematic(lib: str, workers: int) -> pd.DataFrame:
    rows = read(lib)
    spec = LIBS[lib]
    jobs = [(r, spec.z_offset, spec.z_offset > 0) for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        out = pd.DataFrame(list(ex.map(kinematic_one, jobs, chunksize=4)))
    path = OUT / lib / "qc" / "kinematic.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"[qc kinematic] {lib}: {len(out)} clips -> {path}")
    return out


def replay(lib: str, repeats: int) -> pd.DataFrame:
    from dataclasses import replace

    import torch

    from imagidex.envs import datasets
    from imagidex.eval.policy_eval import base_args, conditions
    from imagidex.eval.rollouts import rollout
    d = datasets.load(f"bench:{lib}")
    args = replace(conditions(base_args(d, repeats), d)["clean"], residual_action=True)
    r = rollout(args, lambda obs, goal: torch.zeros(obs.shape[0], 26, device=obs.device), 0.0)
    clip = r["clip"].cpu().numpy()
    steps = r["valid"][1:].sum(0).cpu().numpy()
    df = pd.DataFrame({"clip": np.array(r["names"])[clip], "replay_success": r["finished"].cpu().numpy().astype(float),
                       "replay_completion": np.minimum(steps / np.maximum(r["clip_len"].cpu().numpy() - 1, 1), 1.0)})
    df = df.groupby("clip", as_index=False).mean()
    path = OUT / lib / "qc" / "replay.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[qc replay] {lib}: open-loop success {df.replay_success.mean():.3f} over {len(df)} clips -> {path}")
    return df


def report(lib: str) -> pd.DataFrame:
    man = pd.DataFrame(read(lib))[["clip", "object", "split", "seconds"]]
    qc = OUT / lib / "qc"
    df = man.merge(pd.read_csv(qc / "kinematic.csv"), on="clip", how="left").merge(pd.read_csv(qc / "replay.csv"), on="clip", how="left")
    reasons = []
    for _, r in df.iterrows():
        part = {"pen_obj_mm": r.get("pen_obj_part", ""), "pen_table_mm": r.get("pen_table_part", "")}
        why = [f"{k} {r[k]:.3g}" + (f" ({part[k]})" if part.get(k) else "") for k, th in FLAGS.items() if pd.notna(r[k]) and r[k] > th]
        if pd.notna(r.replay_success) and r.replay_success < 0.5:
            why.append(f"open-loop replay fails at {r.replay_completion:.0%}")
        reasons.append("; ".join(why))
    df["flags"] = reasons
    df.to_csv(qc / "qc.csv", index=False)
    flagged = df[df["flags"] != ""]  # df.flags is pandas' DataFrame.flags attribute, not the column
    lines = [f"# {lib}: reference QC", "",
             f"{len(df)} clips. Flag thresholds: " + ", ".join(f"{k} > {v}" for k, v in FLAGS.items()) + ", open-loop replay success < 0.5.",
             "Flagged clips stay in the library (not dropped).", "",
             f"- open-loop replay success: {df.replay_success.mean():.3f} (train {df[df.split == 'train'].replay_success.mean():.3f}, "
             f"held out {df[df.split == 'held_out'].replay_success.mean():.3f})",
             *[f"- {k} > {v}: {int((df[k] > v).sum())} clips (median {df[k].median():.3g}, max {df[k].max():.3g})" for k, v in FLAGS.items()],
             f"- flagged by anything: {len(flagged)} / {len(df)}", "", "| clip | object | split | flags |", "|---|---|---|---|",
             *[f"| {r.clip} | {r.object} | {r.split} | {r.flags} |" for r in flagged.itertuples()]]
    (qc / "flagged.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Reference quality check of a benchmark library.")
    ap.add_argument("cmd", choices=("kinematic", "replay", "report"))
    ap.add_argument("lib")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "kinematic":
        import os
        os.environ["MUJOCO_GL"] = "disable"  # no rendering here; CPU nodes have no EGL
    {"kinematic": lambda: kinematic(a.lib, a.workers), "replay": lambda: replay(a.lib, a.repeats), "report": lambda: report(a.lib)}[a.cmd]()


if __name__ == "__main__":
    main()
