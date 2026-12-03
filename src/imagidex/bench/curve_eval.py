"""Learning curve of one training run: every saved checkpoint, its training clock, sim steps and tracking success.

    imagidex-bench-curve wm  wm_taco_m  --lib taco_m        # run name under $IMAGIDEX_LOGS, or a run directory
    imagidex-bench-curve ppo ppo_taco_m --lib taco_m
    imagidex-bench-curve wm  wm_taco_m  --lib taco_m --clips n:20 --name wm_n20

Success: our evaluator (imagidex.eval.rollouts.rollout), clean condition, deterministic policy, every clip of the library
from frame 0 in --repeats worlds, per-frame termination (wrist or object more than 5 cm off, object more than 0.8 rad off);
a world succeeds when it reaches the clip end. Reported separately for training and held-out clips.

Training clock: GPU wall-clock hours of training only (no evaluation), summed over resumed segments:
    WM   the run's tensorboard ``time/hours`` (process time from the first sim step, includes torch.compile), per segment;
         a resumed segment starts from the clock of the checkpoint it resumed from, so work lost to a crash is not counted.
    PPO  rsl_rl's per-iteration ``Perf/collection time`` + ``Perf/learning_time``, summed (excludes the ~1 min env build).
Sim steps: environment transitions, i.e. vectorised steps x number of worlds.
    WM   checkpoint ``sim_steps`` (vectorised steps, kept across resumes) x num_envs from config.json.
    PPO  iterations done x 24 steps per env x num_envs (the run's num_envs file, written by imagidex-train-ppo).

Writes runs/bench/<lib>/<name>/curve.csv (name defaults to the method; one row per checkpoint) and caches per-checkpoint
results in eval/. --clips evaluates only the clips a selection keeps (imagidex.bench.select).

--criteria ours,dextrack,maniptrans[,quasisim] additionally plays every clip once more without early termination
(imagidex.eval.paper_metrics rollout, too_far only logged) and scores it with imagidex.bench.criteria; curve.csv then gains
<column>_train / <column>_held for each success column (ours, dextrack_20, dextrack_40, maniptrans, quasisim_10/15),
cached per checkpoint in eval/<iteration>_criteria.csv. Without --criteria nothing changes.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from imagidex.paths import LOGS, RUNS

OUT = RUNS / "bench"
PPO_STEPS_PER_ENV = 24


def scalars(log_dir: Path, tag_filter) -> dict[str, list[tuple[float, int, float]]]:
    """(wall_time, step, value) per tag, from every event file under log_dir, in wall-time order."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out: dict[str, list] = {}
    for f in sorted(log_dir.rglob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            if tag_filter(tag):
                out.setdefault(tag, []).extend((e.wall_time, e.step, e.value) for e in ea.Scalars(tag))
    return {k: sorted(v) for k, v in out.items()}


def wm_clock(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """(iterations, cumulative training hours) from time/hours, stitched across resumed segments."""
    ev = scalars(run / "tb", lambda t: t == "time/hours").get("time/hours", [])
    segs, cur = [], []
    for w, s, v in ev:
        if cur and v < cur[-1][1]:  # the clock restarted: a resumed segment
            segs.append(cur)
            cur = []
        cur.append((s, v))
    if cur:
        segs.append(cur)
    its, hrs = np.zeros(0), np.zeros(0)
    for seg in segs:
        s = np.array([p[0] for p in seg], float)
        h = np.array([p[1] for p in seg], float)
        start = s[0] - 50  # log interval: the segment resumed about here
        base = float(np.interp(start, its, hrs)) if len(its) else 0.0
        keep = its < s[0]  # a later segment overrides steps it repeats
        its, hrs = np.concatenate([its[keep], s]), np.concatenate([hrs[keep], base + h])
    return its, hrs


def ppo_clock(run: Path) -> tuple[np.ndarray, np.ndarray]:
    ev = scalars(run, lambda t: t.startswith("Perf/") and ("collection" in t or "learning" in t))
    per_it: dict[int, float] = {}
    for tag, rows in ev.items():
        last = {}
        for w, s, v in rows:
            last[s] = v  # a resumed run repeats some iterations; keep the latest
        for s, v in last.items():
            per_it[s] = per_it.get(s, 0.0) + v
    if not per_it:
        return np.zeros(0), np.zeros(0)
    its = np.array(sorted(per_it), float)
    secs = np.array([per_it[int(i)] for i in its])
    return its + 1, np.cumsum(secs) / 3600  # tensorboard step i is the (i+1)-th iteration


def checkpoints(method: str, run: Path) -> list[tuple[int, Path]]:
    out = []
    if method == "wm":
        for p in run.glob("ckpt_*.pt"):
            if re.fullmatch(r"ckpt_\d+\.pt", p.name):
                out.append((int(p.stem.split("_")[1]), p))
        latest = run / "ckpt_latest.pt"
        if latest.exists():
            it = int(torch.load(latest, map_location="cpu", weights_only=False)["iteration"])
            if it not in {i for i, _ in out}:
                out.append((it, latest))
    else:
        for p in run.glob("model_*.pt"):
            out.append((int(p.stem.split("_")[1]), p))
    return sorted(out)


def policy_fn(method: str, ckpt: Path, d):
    from imagidex.eval.load import load_act
    act = load_act(method, ckpt, d, "cuda:0")
    return act, getattr(act, "sim_steps", None) if method == "wm" else None


def eval_args(method: str, ckpt: Path, d, repeats: int):
    from imagidex.eval.policy_eval import base_args, conditions
    args = conditions(base_args(d, repeats), d)["clean"]
    if method == "ppo" and (ckpt.parent / "residual").exists():
        args = replace(args, residual_action=True)
    return args


def evaluate(method: str, ckpt: Path, d, repeats: int) -> tuple[pd.DataFrame, int | None]:
    from imagidex.eval.rollouts import rollout
    act, sim_steps = policy_fn(method, ckpt, d)
    args = eval_args(method, ckpt, d, repeats)
    r = rollout(args, act, 0.0)
    clip = r["clip"].cpu().numpy()
    held = {Path(c.path).stem for c in d.held_out}
    names = np.array(r["names"])[clip]
    df = pd.DataFrame({"clip": names, "split": np.where(np.isin(names, list(held)), "held_out", "train"),
                       "success": r["finished"].cpu().numpy().astype(float)})
    return df, sim_steps


def evaluate_criteria(method: str, ckpt: Path, d, repeats: int, criteria: tuple[str, ...]) -> pd.DataFrame:
    """Per world: clip, split and imagidex.bench.criteria.score columns, on eval_paper_metrics' rollout without early termination
    (same clean condition and worlds as evaluate; too_far never fires but its flags feed the "ours" criterion)."""
    from imagidex.bench.criteria import model_for, needs_model, score
    from imagidex.envs import grasp_env
    from imagidex.eval import paper_metrics as eval_paper_metrics
    act, _ = policy_fn(method, ckpt, d)
    args = eval_args(method, ckpt, d, repeats)
    original = grasp_env.too_far
    grasp_env.too_far = lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    try:
        r = eval_paper_metrics.rollout(args, act, original)
    finally:
        grasp_env.too_far = original
    model = model_for(d) if needs_model(criteria) else None
    df = score(r["sim"], r["ref"], r["valid"], r["finished"], r["clip_len"], criteria, model, viol=r["viol"])
    names = r["names"][r["clip"]]
    held = {Path(c.path).stem for c in d.held_out}
    df.insert(0, "clip", names)
    df.insert(1, "split", np.where(np.isin(names, list(held)), "held_out", "train"))
    return df


def criteria_columns(method: str, it: int, ck: Path, d, repeats: int, criteria: tuple[str, ...], out: Path) -> dict:
    """<column>_train / <column>_held of one checkpoint; the per-world table is cached and extended when criteria grow."""
    from imagidex.bench.criteria import NAMES, success_columns
    cache = out / "eval" / f"{it:07d}_criteria.csv"
    cols = success_columns(criteria)
    df = pd.read_csv(cache) if cache.exists() else None
    if df is None or not set(cols) <= set(df.columns):
        have = [] if df is None else [n for n in NAMES if set(success_columns((n,))) <= set(df.columns)]
        run = tuple(dict.fromkeys(have + list(criteria)))
        t0 = time.time()
        df = evaluate_criteria(method, ck, d, repeats, run)
        df.to_csv(cache, index=False)
        print(f"[curve] {method} it {it} criteria: " + " ".join(f"{c} {df[df.split == 'train'][c].mean():.3f}/{df[df.split == 'held_out'][c].mean():.3f}"
                                                              for c in success_columns(run)) + f" (train/held, {time.time() - t0:.0f} s)", flush=True)
    row = {}
    for c in cols:
        row[f"{c}_train"] = df[df.split == "train"][c].mean()
        row[f"{c}_held"] = df[df.split == "held_out"][c].mean() if (df.split == "held_out").any() else np.nan
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=("wm", "ppo"))
    ap.add_argument("run", help="run name under $IMAGIDEX_LOGS (default logs/), or a run directory (contains a /)")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-checkpoints", type=int, help="smoke tests: only the last few")
    ap.add_argument("--name", help="output folder under runs/bench/<lib>/ (default: the method)")
    ap.add_argument("--clips", help="evaluate only these clips: all | n:K | clip:<stem> | file:<path> (imagidex.bench.select)")
    ap.add_argument("--criteria", help="also score paper criteria without early termination: comma list of "
                    "ours,dextrack,maniptrans,quasisim (imagidex.bench.criteria)")
    a = ap.parse_args()
    criteria = ()
    if a.criteria:
        from imagidex.bench.criteria import parse
        criteria = parse(a.criteria)
    from imagidex.bench.select import select_clips
    from imagidex.envs import datasets
    d = select_clips(datasets.load(f"bench:{a.lib}"), a.clips)
    run = LOGS / a.run if "/" not in a.run and "\\" not in a.run else Path(a.run).resolve()
    out = OUT / a.lib / (a.name or a.method)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    cks = checkpoints(a.method, run)
    if a.max_checkpoints:
        cks = cks[-a.max_checkpoints:]
    gpu = (run / "gpu.txt").read_text().split("\n")[0].strip() if (run / "gpu.txt").exists() else ""
    if a.method == "wm":
        num_envs = json.loads((run / "config.json").read_text())["env"]["num_envs"]
    elif (run / "num_envs").exists():
        num_envs = int((run / "num_envs").read_text())
    else:
        raise SystemExit(f"{run}/num_envs is missing: write the PPO run's --num-envs into it (imagidex-train-ppo does)")
    rows = []
    for it, ck in cks:
        cache = out / "eval" / f"{it:07d}.csv"
        if not cache.exists():
            t0 = time.time()
            df, sim_steps = evaluate(a.method, ck, d, a.repeats)
            df["sim_steps"] = sim_steps if sim_steps is not None else -1
            df.to_csv(cache, index=False)
            print(f"[curve] {a.method} it {it}: train {df[df.split == 'train'].success.mean():.3f} held {df[df.split == 'held_out'].success.mean():.3f}"
                  f" ({time.time() - t0:.0f} s)", flush=True)
        df = pd.read_csv(cache)
        # rsl_rl saves model_<it>.pt after the update of iteration it, so that policy has done it + 1 iterations;
        # a WM ckpt_<it>.pt is saved after it iterations and records its own vector steps.
        done = it if a.method == "wm" else it + 1
        vec_steps = int(df.sim_steps.iloc[0]) if a.method == "wm" else done * PPO_STEPS_PER_ENV
        rows.append({"iteration": it, "iterations_done": done, "sim_steps": vec_steps * num_envs,
                     "train_success": df[df.split == "train"].success.mean(),
                     "held_success": df[df.split == "held_out"].success.mean() if (df.split == "held_out").any() else np.nan,
                     "n_train": int((df.split == "train").sum()), "n_held": int((df.split == "held_out").sum()), "checkpoint": ck.name})
        if criteria:
            rows[-1].update(criteria_columns(a.method, it, ck, d, a.repeats, criteria, out))
    its, hrs = wm_clock(run) if a.method == "wm" else ppo_clock(run)
    curve = pd.DataFrame(rows)
    # clock after the iterations the checkpoint has done (PPO: tensorboard stops one iteration short of the last save,
    # so the last PPO point misses that iteration's few seconds)
    curve["gpu_hours"] = np.interp(curve.iterations_done, its, hrs, left=0.0) if len(its) else np.nan
    curve["gpu"] = gpu
    curve.to_csv(out / "curve.csv", index=False)
    print(curve.to_string(index=False))


if __name__ == "__main__":
    main()
