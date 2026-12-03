"""Figures for one bench library: tracking success against training clock and against sim steps, WM and PPO.

    imagidex-plot taco_m                                   # runs/bench/taco_m/{wm,ppo}/curve.csv -> runs/bench/taco_m/plot/
    imagidex-plot --from-json taco_m dextrack_taco         # redraw the published curves (imagidex/bench/results/*.json)

Speed-up at equal success: for a success level s, t_X(s) is the first point where method X's training-clip curve reaches s
(linear interpolation between neighbouring checkpoints). Speed-up = t_PPO(s) / t_WM(s), on the clock axis and on the
sim-step axis. Levels: half and 90 % of the lower of the two curves' maxima, so both curves reach them, and PPO's best.
When PPO never reaches a level WM reaches, the JSON says so instead of a number.

The 1000x reference line is the PPO curve moved left by a factor 1000: a WM curve on that line would be 1000x faster. It is
drawn for scale only; the measured speed-up is what the labels say.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from imagidex.bench.libs import LIBS, MANIFESTS
from imagidex.paths import RUNS as _RUNS

RUNS = _RUNS / "bench"
RESULTS = Path(__file__).resolve().parent / "results"  # the published curves
REF_FACTOR = 1000.0


def first_reach(x: np.ndarray, y: np.ndarray, level: float) -> float | None:
    """Smallest x at which the piecewise-linear curve (x, y) first reaches level."""
    for i in range(len(y)):
        if y[i] >= level:
            if i == 0:
                return float(x[0])
            f = (level - y[i - 1]) / (y[i] - y[i - 1])
            return float(x[i - 1] + f * (x[i] - x[i - 1]))
    return None


def speedups(wm: pd.DataFrame, ppo: pd.DataFrame) -> list[dict]:
    """Speed-up at three success levels. ``bound`` says when a number is only a bound: a curve that is already above
    the level at its first checkpoint reached it at an unknown earlier time ("lower" when that is WM: the true speed-up
    is larger; "upper" when that is PPO)."""
    top = min(wm.train_success.max(), ppo.train_success.max())
    # exact fractions: rounding the level to a whole percent moved the 90 % factor by up to 60 % where a curve is flat
    levels = [(float(f * top), f, None) for f in (0.5, 0.9)] + [(float(ppo.train_success.max()), None, "best PPO success")]
    wm, ppo = wm[wm.gpu_hours > 0], ppo[ppo.gpu_hours > 0]  # a log axis has no zero; iteration-0 checkpoints carry no clock
    out = []
    for s, frac, note in levels:
        row = {"level": s, "of_lower_max": frac, "note": note}
        for axis in ("gpu_hours", "sim_steps"):
            tw, tp = first_reach(wm[axis].values, wm.train_success.values, s), first_reach(ppo[axis].values, ppo.train_success.values, s)
            row[f"wm_{axis}"], row[f"ppo_{axis}"] = tw, tp
            row[f"speedup_{axis}"] = (tp / tw) if (tw and tp) else None
        bound = []
        if wm.train_success.values[0] >= s:
            bound.append("lower")
        if ppo.train_success.values[0] >= s:
            bound.append("upper")
        row["bound"] = "+".join(bound) or None
        out.append(row)
    return out


def fmt_speedup(row: dict, key: str) -> str:
    v = row[key]
    if v is None:
        return "PPO never reaches it" if row[key.replace("speedup", "wm")] else "WM never reaches it"
    return {"lower": "≥", "upper": "≤"}.get(row["bound"] or "", "") + f"{v:.1f}×"


def summarize(lib: str, wm: pd.DataFrame, ppo: pd.DataFrame, meta: dict) -> dict:
    series = {}
    for name, df in (("WM", wm), ("PPO", ppo)):
        # 7 digits: the report rounds once more for display, and two roundings printed 556/614 as 90.5 %
        series[name] = [{"it": int(getattr(r, "iterations_done", r.iteration)), "h": round(float(r.gpu_hours), 7), "steps": int(r.sim_steps),
                         "train": round(float(r.train_success), 7),
                         "held": None if pd.isna(r.held_success) else round(float(r.held_success), 7)} for r in df.itertuples()]
    sp = speedups(wm, ppo)
    best = max((r["speedup_gpu_hours"] or 0) for r in sp)
    return {"lib": lib, "title": LIBS[lib].title if lib in LIBS else meta.get("title", lib), **meta, "series": series, "speedups": sp,
            "reference_factor": REF_FACTOR,
            "reaches_reference": bool(best >= REF_FACTOR),
            "final": {k: {"train": series[k][-1]["train"], "held": series[k][-1]["held"]} for k in series},
            "best": {k: max(series[k], key=lambda p: p["train"]) for k in series}}


def figure(res: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"WM": "#2a78d6", "PPO": "#eb6834"}
    for axis, xlabel, scale in (("h", "training clock (GPU hours)", 1.0), ("steps", "sim steps (environment transitions)", 1.0)):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
        for name in ("PPO", "WM"):
            pts = [p for p in res["series"][name] if p[axis] > 0]
            x = np.array([p[axis] for p in pts]) * scale
            ax.plot(x, [p["train"] * 100 for p in pts], "-o", ms=3, color=colors[name], label=f"{name} training clips")
            held = [(xi, p["held"] * 100) for xi, p in zip(x, pts) if p["held"] is not None]
            if held:
                ax.plot(*zip(*held), "--", color=colors[name], alpha=0.6, lw=1, label=f"{name} held-out clips")
        ref = [p for p in res["series"]["PPO"] if p[axis] > 0]
        ax.plot([p[axis] / REF_FACTOR for p in ref], [p["train"] * 100 for p in ref], ":", color="#7d838a", lw=1.2,
                label=f"PPO shifted {REF_FACTOR:.0f}x left (reference)")
        key = "speedup_gpu_hours" if axis == "h" else "speedup_sim_steps"
        lines = [f"{s['level'] * 100:.1f}%: {fmt_speedup(s, key)}" for s in res["speedups"]]
        ax.text(0.02, 0.97, "speed-up at equal success: " + "; ".join(lines), transform=ax.transAxes, va="top", fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("tracking success (%)")
        ax.set_ylim(0, 100)
        ax.set_title(res["title"], fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / f"{res['lib']}_{'clock' if axis == 'h' else 'steps'}.png")
        plt.close(fig)


QC_FLAGS = {"pen_obj_mm": 10.0, "pen_table_mm": 10.0, "float_frac": 0.05, "limit_rad": 0.05}  # = imagidex.bench.qc.FLAGS


def qc_summary(q: pd.DataFrame) -> dict:
    """What the reference QC flagged, per check (imagidex.bench.qc thresholds; replay fails below 0.5 success)."""
    kin = np.zeros(len(q), bool)
    by = {}
    for k, th in QC_FLAGS.items():
        over = (q[k] > th).fillna(False).to_numpy()
        kin |= over
        by[k] = {"n": int(over.sum()), "median": round(float(q[k].median()), 3), "max": round(float(q[k].max()), 3),
                 "measured": bool((q[k].fillna(0) != 0).any())}
    rep_fail = (q.replay_success < 0.5).fillna(False).to_numpy()
    return {"clips": len(q), "flagged": int((q["flags"].fillna("") != "").sum()), "kinematic": int(kin.sum()),
            "replay_only": int((rep_fail & ~kin).sum()), "by_flag": by,
            "replay_success": round(float(q.replay_success.mean()), 4), "replay_fail": int(rep_fail.sum()),
            "replay_completion_median": round(float(q.replay_completion.median()), 3),
            "replay_completion_max": round(float(q.replay_completion.max()), 3)}


def from_runs(lib: str) -> dict:
    wm = pd.read_csv(RUNS / lib / "wm" / "curve.csv").sort_values("iteration")
    ppo = pd.read_csv(RUNS / lib / "ppo" / "curve.csv").sort_values("iteration")
    # rsl_rl's model_0 (one iteration, never above 0 %) is a save artefact with no WM counterpart; leave it out
    ppo = ppo[ppo.iteration > 0]
    man = MANIFESTS / f"{lib}.csv"
    split = pd.read_csv(man).split.value_counts() if man.exists() else None
    n_tr, n_he = int(wm.n_train.iloc[-1]), int(wm.n_held.iloc[-1])  # evaluation worlds (clips x repeats)
    meta = {"source": "bench", "gpu": {"WM": str(wm.gpu.iloc[0]), "PPO": str(ppo.gpu.iloc[0])}, "seed": 0,
            "n_train_worlds": n_tr, "n_held_worlds": n_he,
            "n_train": int(split.get("train", 0)) if split is not None else n_tr // 2,
            "n_held": int(split.get("held_out", 0)) if split is not None else n_he // 2}
    qc = RUNS / lib / "qc" / "qc.csv"
    if qc.exists():
        meta["qc"] = qc_summary(pd.read_csv(qc))
    return summarize(lib, wm, ppo, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="WM vs PPO figures and speed-ups of benchmark libraries.")
    ap.add_argument("libs", nargs="+")
    ap.add_argument("--from-json", action="store_true", help="redraw from the published imagidex/bench/results/<lib>.json")
    a = ap.parse_args()
    for lib in a.libs:
        out = RUNS / lib / "plot"
        out.mkdir(parents=True, exist_ok=True)
        if a.from_json:
            res = json.loads((RESULTS / f"{lib}.json").read_text())
        else:
            res = from_runs(lib)
            (out / f"{lib}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        figure(res, out)
        print(lib, json.dumps(res["speedups"], ensure_ascii=False))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
