"""Success criteria of the papers next to ours, on per-frame simulated and reference states.

    from imagidex.bench.criteria import score
    df = score(sim, ref, valid, finished, clip_len, ("ours", "dextrack", "maniptrans"), model)

sim / ref: (T, n, D) qpos-style arrays [root pos, root quat wxyz, J joints, object pos, object quat wxyz] as
imagidex.eval.paper_metrics.rollout() stores them (D = 34, J = 20 on Wuji 2.1; other hands only change J). valid (T, n):
the frame belongs to the world's episode; finished (n,): the episode reached the clip end; clip_len (n,): frames of the
world's clip. The per-frame errors and every threshold are those of eval_paper_metrics.metrics(), which this reuses
(quat_angle, keypoints). Criteria, all in imagidex/bench/criteria/<name>.py:
    ours        every frame wrist and object within 5 cm and object within 0.8 rad, to the clip end
    dextrack    clip means: T < 10 cm, R < 20 (40) deg, 0.5 E_wrist + 0.5 E_finger < 0.8 (1.2)
    maniptrans  clip means: E_r < 30 deg, E_t < 3 cm, E_j < 8 cm, E_ft < 6 cm (needs the MuJoCo model for keypoints)
    quasisim    clip means: R, T, MPJPE < 10 deg-10 cm-10 cm (15-15-15) (needs the model)

Additions to eval_paper_metrics.metrics(), nothing changed: ``viol`` (T, n) may be given (the simulator's own too_far
flags, as rollout() records them); without it a frame violates when wrist or object is more than TERMINATION_THRESHOLDS
off, from the same float64 errors. One row per world, worlds without a valid frame included (NaN errors, never
successful). Heavy imports (torch, MuJoCo, mjlab via eval_paper_metrics) happen inside the functions.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ("ours", "dextrack", "maniptrans", "quasisim")
DEFAULT = ("ours", "dextrack", "maniptrans")


def _epm():
    """imagidex.eval.paper_metrics, the formulas every criterion here reuses."""
    from imagidex.eval import paper_metrics as eval_paper_metrics
    return eval_paper_metrics


def module(name: str):
    if name not in NAMES:
        raise ValueError(f"criterion {name}: expected one of {NAMES}")
    return importlib.import_module(f"imagidex.bench.criteria.{name}")


def parse(spec: str | tuple | list | None) -> tuple[str, ...]:
    """"ours,dextrack" or a sequence -> validated names in the given order, duplicates dropped."""
    names = spec.split(",") if isinstance(spec, str) else list(spec or ())
    out = tuple(dict.fromkeys(n.strip() for n in names if n.strip()))
    for n in out:
        module(n)
    return out


def needs_model(criteria) -> bool:
    return any(module(c).NEEDS_KEYPOINTS for c in parse(criteria))


def success_columns(criteria) -> list[str]:
    """The boolean per-world columns the criteria add, e.g. ours, dextrack_20, dextrack_40, maniptrans."""
    return [c for n in parse(criteria) for c in module(n).COLUMNS]


def model_for(d):
    """The CPU model eval_paper_metrics uses for keypoints: hand, table and the first training object (hand keypoints do
    not depend on the object; the object only fills the qpos layout)."""
    from imagidex.scene import build_model
    return build_model(Path(d.object_dirs[d.train[0].object]), d.physics, table=True, moving_wrist=True)


def frame_errors(sim: np.ndarray, ref: np.ndarray, valid: np.ndarray, model=None, viol: np.ndarray | None = None) -> pd.DataFrame:
    """One row per valid frame: env and the errors of eval_paper_metrics.metrics (joint_cm, tip_cm only with a model)."""
    epm = _epm()
    t_idx, e_idx = np.nonzero(valid)
    s, f = sim[t_idx, e_idx].astype(np.float64), ref[t_idx, e_idx].astype(np.float64)
    obj_r = epm.quat_angle(s[:, -4:], f[:, -4:])
    df = pd.DataFrame({
        "env": e_idx,
        "obj_t_m": np.linalg.norm(s[:, -7:-4] - f[:, -7:-4], axis=-1),
        "obj_r_deg": np.degrees(obj_r),
        "wrist_t_m": np.linalg.norm(s[:, 0:3] - f[:, 0:3], axis=-1),
        "wrist_r_rad": epm.quat_angle(s[:, 3:7], f[:, 3:7]),
        "finger_rad": np.abs(s[:, 7:-7] - f[:, 7:-7]).mean(-1),
    })
    if model is not None:
        kerr = np.linalg.norm(epm.keypoints(model, s) - epm.keypoints(model, f), axis=-1)
        df["joint_cm"] = kerr[:, :21].mean(-1) * 100.0
        df["tip_cm"] = kerr[:, 21:].mean(-1) * 100.0
    if viol is None:
        from imagidex.envs.rewards import TERMINATION_THRESHOLDS
        root_m, obj_m, rot_rad = TERMINATION_THRESHOLDS
        df["viol"] = (df.wrist_t_m.to_numpy() > root_m) | (df.obj_t_m.to_numpy() > obj_m) | (obj_r > rot_rad)
    else:
        df["viol"] = np.asarray(viol)[t_idx, e_idx]
    return df


def score(sim, ref, valid, finished, clip_len, criteria=DEFAULT, model=None, viol=None) -> pd.DataFrame:
    """Per world (index env): mean errors, frames, completed, violations, then each criterion's success columns."""
    criteria = parse(criteria)
    if model is None and needs_model(criteria):
        raise ValueError(f"criteria {criteria} need the MuJoCo model for hand keypoints (imagidex.bench.criteria.model_for)")
    sim, ref, valid = (np.asarray(x) for x in (sim, ref, valid))
    finished, clip_len = np.asarray(finished, bool), np.asarray(clip_len)
    n = sim.shape[1]
    keep = model if needs_model(criteria) else None
    per_frame = frame_errors(sim, ref, valid, keep, viol)
    g = per_frame.groupby("env")
    w = g.mean().drop(columns=["viol"]).reindex(range(n))
    w.index.name = "env"
    w["frames"] = g.size().reindex(range(n), fill_value=0).astype(int)
    w["completed"] = finished & (w.frames.to_numpy() >= clip_len - 1)
    w["violations"] = g.viol.sum().reindex(range(n), fill_value=0).astype(int)
    for name in criteria:
        for col, v in module(name).judge(w).items():  # success columns (bool) and helper errors (dextrack_hand)
            w[col] = v
    return w
