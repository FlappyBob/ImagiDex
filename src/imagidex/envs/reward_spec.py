"""Reward specs: a reward written as weighted terms over named tracking quantities (a dict, e.g. loaded from yaml).

An extension point for comparing other papers' tracking rewards under the same learner; the default reward does not use it.

With ``GraspRewardCfg.spec`` set, ``AnalyticHeads.reward`` calls ``spec_reward_terms`` instead of ``grasp_reward_terms``,
in the simulator and in imagination alike. Every quantity is a function of the 66-d state, the actions, the tracked bodies
and the reference frame with a finite gradient: distances carry an epsilon as ``rewards.distance`` does, absolute values
are smoothed the same way. Clips, thresholds and gates cut the gradient only where they switch a term off, as our success
bonus does. A spec restating our reward reproduces ``grasp_reward_terms`` exactly.

Spec (the yaml as a dict):
    dt_scale     multiply every term by ``GraspRewardCfg.dt`` (0.02 s), as ours does; the papers' rewards are per step
    termination  [root pos m, object pos m, object rot rad] or null; read by the caller, not here
    terms        list, in logging order, of
        name        key of the returned dict (``AnalyticHeads.term_names``)
        quantity    a name in QUANTITIES, or {name: coef, ...} for their weighted sum
        kind        exp: w exp(-e / std) or w exp(-scale e);  exp_sq: w exp(-scale e^2) (std: exp(-e^2 / std^2));
                    linear: w e + bias;  inv: w / (1 + scale e)
        weight, scale | std, bias (linear only)
        clip        e = min(e, clip) before the kind
        below       the term is 0 where e > below (after the clip)
        gate        list of {quantity, max[, bodies]}: the term is 0 unless every gate quantity <= max (a gate does not
                    inherit the term's bodies)
        window      goal | hold: multiplied by the reference's goal-window or hold mask
        bodies      tracked bodies of a body quantity: a list of KEYPOINT_NAMES, or all | tips | fingers (all but the wrist) |
                    knuckles (index/middle/ring MCP; their mean is the papers' palm point)
        object_rms, hand_max   thresholds of goal_success (default: ours)
        source      the official code it transcribes (documentation only)
    omitted      list of {name, reason}: official terms that are not computable from our state (documentation only)
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from imagidex.envs.rewards import GraspRewardCfg, distance, from_frame, quat_box_minus, sq_quat_err, to_frame
from imagidex.hand import KEYPOINT_NAMES
from imagidex.world_model.state_spec import NQ

KINDS = ("exp", "exp_sq", "linear", "inv")
WINDOWS = ("goal", "hold")
TERM_KEYS = {"name", "quantity", "kind", "weight", "scale", "std", "bias", "clip", "below", "gate", "window", "bodies",
             "object_rms", "hand_max", "source", "note"}
GATE_KEYS = {"quantity", "max", "bodies"}
SPEC_KEYS = {"name", "source", "dt_scale", "termination", "terms", "omitted"}
BODY_SETS = {
    "all": tuple(range(len(KEYPOINT_NAMES))),
    "tips": tuple(i for i, n in enumerate(KEYPOINT_NAMES) if n.endswith("_tip")),
    "fingers": tuple(range(1, len(KEYPOINT_NAMES))),
    # MCP row of index, middle, ring: its mean is where Allegro's palm_link origin sits (its index/middle/ring joint_0/4/8
    # are at z ~ 0 of palm_link) and within ~3 cm of LEAP's palm_lower origin; r_wrist is 8-9 cm behind it.
    "knuckles": tuple(KEYPOINT_NAMES.index(f"r_{f}_proximal_abd") for f in ("index_finger", "middle_finger", "ring_finger")),
}
# Upper bounds of bounded quantities, for spec_max_step_reward of a positive linear term without a clip.
QUANTITY_MAX = {"failed": 1.0, "goal_success": 1.0}


def _sabs(x: torch.Tensor) -> torch.Tensor:
    """|x| with a finite, non-zero-width gradient at zero (same epsilon as rewards.distance)."""
    return torch.sqrt(x * x + 1.0e-10)


class _Call:
    """Inputs of one reward call and the pieces several quantities share, computed once."""

    def __init__(self, heads, s, action, prev_action, ref, bodies, failed):
        self.heads, self.ref, self.b = heads, ref, bodies
        self.action, self.prev_action, self.failed = action, prev_action, failed
        self.obj_pos, self.obj_quat = s[..., 27:30], s[..., 30:34]
        self.joint_pos, self.joint_vel = s[..., 7:27], s[..., NQ + 6:NQ + 26]
        self.cache: dict[str, torch.Tensor] = {}

    def shared(self, key: str, fn: Callable[[], torch.Tensor]) -> torch.Tensor:
        if key not in self.cache:
            self.cache[key] = fn()
        return self.cache[key]

    def rows(self, t: dict, default: str) -> list[int]:
        sel = t.get("bodies", default)
        if isinstance(sel, str):
            return list(self.heads.tip_rows) if sel == "tips" else list(BODY_SETS[sel])
        return [KEYPOINT_NAMES.index(n) for n in sel]

    # Object keypoints, exactly as grasp_reward_terms builds them.
    def kp(self):
        return self.shared("kp", lambda: from_frame(self.obj_pos, self.obj_quat, self.heads.targets.keypoints[self.ref.object_id]))

    def ref_kp(self):
        return self.shared("ref_kp", lambda: from_frame(self.ref.obj_pos, self.ref.obj_quat, self.heads.targets.keypoints[self.ref.object_id]))

    def kp_in_wrist(self):
        return self.shared("kp_in_wrist", lambda: to_frame(self.b["pos"][..., 0, :], self.b["quat"][..., 0, :], self.kp()))

    def window(self, name: str) -> torch.Tensor:
        return self.ref.goal_window if name == "goal" else self.ref.in_hold


def _body_diff(c: _Call, t: dict, key: str, ref_key: str, default: str):
    rows = c.rows(t, default)
    return c.b[key][..., rows, :], getattr(c.ref, ref_key)[..., rows, :]


def _goal_object(c: _Call, t: dict) -> torch.Tensor:
    goal = c.heads.targets.goal_keypoints_in_wrist[c.ref.clip_id]
    return c.shared("goal_object", lambda: torch.sqrt(((c.kp_in_wrist() - goal) ** 2).sum(-1).mean(-1) + 1.0e-10))


def _goal_hand(c: _Call, t: dict) -> torch.Tensor:
    goal = c.heads.targets.goal_hand_in_object[c.ref.clip_id]
    return c.shared("goal_hand", lambda: distance(to_frame(c.obj_pos, c.obj_quat, c.b["pos"]), goal).amax(-1))


def _goal_success(c: _Call, t: dict) -> torch.Tensor:
    d = GraspRewardCfg()
    ok = (_goal_object(c, t) < float(t.get("object_rms", d.success_object_rms))) & (_goal_hand(c, t) <= float(t.get("hand_max", d.success_hand_max)))
    return ok.to(c.obj_pos.dtype)


def _wrist(c: _Call, key: str, ref_key: str):
    return c.b[key][..., 0, :], getattr(c.ref, ref_key)[..., 0, :]


def _fingertip_in_object(c: _Call, t: dict) -> torch.Tensor:
    rows = c.rows(t, "tips")
    r = c.ref
    return distance(to_frame(c.obj_pos, c.obj_quat, c.b["pos"][..., rows, :]), to_frame(r.obj_pos, r.obj_quat, r.body_pos[..., rows, :])).mean(-1)


# name -> f(call, term) -> (N,). Units: m, rad, m/s, rad/s; body quantities over the term's ``bodies``.
QUANTITIES: dict[str, Callable[[_Call, dict], torch.Tensor]] = {
    # wrist = tracked body 0 (r_wrist), world frame
    "wrist_pos_err": lambda c, t: distance(*_wrist(c, "pos", "body_pos")),
    "wrist_pos_err_l1": lambda c, t: _sabs(torch.sub(*_wrist(c, "pos", "body_pos"))).sum(-1),
    "wrist_rot_err": lambda c, t: torch.sqrt(sq_quat_err(*_wrist(c, "quat", "body_quat")) + 1.0e-10),  # geodesic angle
    "wrist_rot_err_l1": lambda c, t: _sabs(quat_box_minus(*_wrist(c, "quat", "body_quat"))).sum(-1),  # L1 of the world rotation vector
    "wrist_lin_vel_err": lambda c, t: distance(*_wrist(c, "lin_vel", "body_lin_vel")),
    "wrist_ang_vel_err": lambda c, t: distance(*_wrist(c, "ang_vel", "body_ang_vel")),
    "wrist_lin_vel_err_mean_abs": lambda c, t: _sabs(torch.sub(*_wrist(c, "lin_vel", "body_lin_vel"))).mean(-1),
    "wrist_ang_vel_err_mean_abs": lambda c, t: _sabs(torch.sub(*_wrist(c, "ang_vel", "body_ang_vel"))).mean(-1),
    # finger joints (20)
    "joint_pos_err_mean_abs": lambda c, t: (c.joint_pos - c.ref.joint_pos).abs().mean(-1),  # as ours (abs, not smoothed)
    "joint_pos_err_l1": lambda c, t: _sabs(c.joint_pos - c.ref.joint_pos).sum(-1),
    "joint_pos_err_l2": lambda c, t: distance(c.joint_pos, c.ref.joint_pos),
    "joint_vel_sq_sum": lambda c, t: (c.joint_vel**2).sum(-1),
    # tracked bodies, world frame
    "body_pos_world_err_mean": lambda c, t: distance(*_body_diff(c, t, "pos", "body_pos", "all")).mean(-1),
    "body_pos_world_err_l1_sum": lambda c, t: _sabs(torch.sub(*_body_diff(c, t, "pos", "body_pos", "all"))).sum(-1).sum(-1),
    "fingertip_pos_world_err_mean": lambda c, t: distance(*_body_diff(c, t, "pos", "body_pos", "tips")).mean(-1),
    "fingertip_in_object_err_mean": _fingertip_in_object,
    "body_lin_vel_err_mean": lambda c, t: distance(*_body_diff(c, t, "lin_vel", "body_lin_vel", "all")).mean(-1),
    "body_ang_vel_err_mean": lambda c, t: distance(*_body_diff(c, t, "ang_vel", "body_ang_vel", "all")).mean(-1),
    "body_lin_vel_err_mean_abs": lambda c, t: _sabs(torch.sub(*_body_diff(c, t, "lin_vel", "body_lin_vel", "all"))).mean(-1).mean(-1),
    "body_ang_vel_err_mean_abs": lambda c, t: _sabs(torch.sub(*_body_diff(c, t, "ang_vel", "body_ang_vel", "all"))).mean(-1).mean(-1),
    # hand to object (no reference): the papers' contact-proxy distances to the object origin
    # palm point = mean of the term's bodies (e.g. knuckles); r_wrist when none are given
    "object_palm_dist": lambda c, t: distance(c.obj_pos, c.b["pos"][..., c.rows(t, "all"), :].mean(-2) if "bodies" in t else c.b["pos"][..., 0, :]),
    "fingertip_object_dist_sum": lambda c, t: distance(c.b["pos"][..., c.rows(t, "tips"), :], c.obj_pos[..., None, :]).sum(-1),
    # object
    "object_pos_err": lambda c, t: distance(c.obj_pos, c.ref.obj_pos),
    "object_rot_err": lambda c, t: torch.sqrt(sq_quat_err(c.obj_quat, c.ref.obj_quat) + 1.0e-10),
    "object_keypoints_world_err_mean": lambda c, t: distance(c.kp(), c.ref_kp()).mean(-1),
    "object_keypoints_in_wrist_err_mean": lambda c, t: distance(
        c.kp_in_wrist(), to_frame(c.ref.body_pos[..., 0, :], c.ref.body_quat[..., 0, :], c.ref_kp())).mean(-1),
    # actions (26: wrist step 6, finger targets 20) and failure
    "action_rate_sq_sum": lambda c, t: ((c.action - c.prev_action) ** 2).sum(-1),
    "action_sq_sum": lambda c, t: (c.action**2).sum(-1),
    "failed": lambda c, t: c.failed,
    # ours' goal window (RMS of object keypoints in the wrist frame, worst hand point in the object frame, both passing)
    "goal_object": _goal_object,
    "goal_hand": _goal_hand,
    "goal_success": _goal_success,
}


def _quantity(c: _Call, q, t: dict) -> torch.Tensor:
    if isinstance(q, str):
        return QUANTITIES[q](c, t)
    out = None
    for name, coef in q.items():
        v = float(coef) * QUANTITIES[name](c, t)
        out = v if out is None else out + v
    return out


def _term(c: _Call, t: dict, dt: float | None) -> torch.Tensor:
    e = _quantity(c, t["quantity"], t)
    if t.get("clip") is not None:
        e = e.clamp(max=float(t["clip"]))
    kind, w = t["kind"], float(t["weight"])
    coef = dt * w if dt is not None else w
    if t.get("window"):
        coef = coef * c.window(t["window"])
    if kind == "exp":
        v = coef * (torch.exp(-e / float(t["std"])) if "std" in t else torch.exp(-float(t["scale"]) * e))
    elif kind == "exp_sq":
        v = coef * (torch.exp(-(e * e) / float(t["std"]) ** 2) if "std" in t else torch.exp(-float(t["scale"]) * (e * e)))
    elif kind == "inv":
        v = coef * (1.0 / (1.0 + float(t["scale"]) * e))
    else:
        v = coef * e
        if t.get("bias"):
            bias = float(t["bias"]) * (dt if dt is not None else 1.0)
            v = v + (bias * c.window(t["window"]) if t.get("window") else bias)
    keep = None
    if t.get("below") is not None:
        keep = e <= float(t["below"])
    for g in t.get("gate") or ():
        ok = _quantity(c, g["quantity"], g) <= float(g["max"])
        keep = ok if keep is None else keep & ok
    if keep is not None:
        v = torch.where(keep, v, torch.zeros_like(v))
    return v


def spec_reward_terms(heads, s_next: torch.Tensor, action: torch.Tensor, prev_action: torch.Tensor, ref, bodies: dict,
                      failed: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-term rewards (N,) of the heads' reward spec plus 'total', in the spec's term order."""
    spec = heads.reward_cfg.spec
    c = _Call(heads, s_next, action, prev_action, ref, bodies, failed)
    dt = heads.reward_cfg.dt if spec.get("dt_scale") else None
    terms = {t["name"]: _term(c, t, dt) for t in spec["terms"]}
    names = [t["name"] for t in spec["terms"]]
    total = terms[names[0]]
    for name in names[1:]:
        total = total + terms[name]
    terms["total"] = total
    return terms


def _peak(t: dict) -> float:
    """Largest value of one term (>= 0: a gate or threshold can always switch it off)."""
    w = float(t["weight"])
    if t["kind"] != "linear":
        return max(w, 0.0)
    bias = float(t.get("bias") or 0.0)
    if w <= 0.0:
        return max(bias, 0.0)
    q = t["quantity"]
    upper = t.get("clip")
    if upper is None and isinstance(q, str):
        upper = QUANTITY_MAX.get(q)
    if upper is None:
        raise ValueError(f"term {t['name']}: a positive linear term needs a clip to bound the max step reward")
    return max(w * float(upper) + bias, 0.0)


def spec_max_step_reward(spec: dict, dt: float) -> float:
    """Largest step reward outside the goal window, as GraspRewardCfg.max_step_reward: windowed terms are left out."""
    total = 0.0
    for t in spec["terms"]:
        if not t.get("window"):
            total = total + _peak(t)
    if total <= 0.0:
        raise ValueError(f"reward spec {spec.get('name')}: max step reward {total} <= 0; returns are reported relative to it")
    return dt * total if spec.get("dt_scale") else total


def _check_bodies(where: str, d: dict) -> None:
    sel = d.get("bodies")
    if sel is None:
        return
    if isinstance(sel, str):
        if sel not in BODY_SETS:
            raise ValueError(f"{where}: bodies {sel!r} is not a list or one of {sorted(BODY_SETS)}")
        return
    bad = [n for n in sel if n not in KEYPOINT_NAMES]
    if bad or not sel:
        raise ValueError(f"{where}: unknown tracked bodies {bad or '(empty)'}; known: {KEYPOINT_NAMES}")


def _check_quantity(where: str, q) -> None:
    names = [q] if isinstance(q, str) else list(q or {})
    bad = [n for n in names if n not in QUANTITIES]
    if bad or not names:
        raise ValueError(f"{where}: unknown quantity {bad or q!r}; known: {sorted(QUANTITIES)}")


def validate(spec: dict) -> None:
    """Raise ValueError on anything spec_reward_terms would trip over later, naming the term."""
    name = spec.get("name", "?")
    unknown = set(spec) - SPEC_KEYS
    if unknown:  # e.g. a misspelt dt_scale would silently leave the terms per step
        raise ValueError(f"reward spec {name}: unknown keys {sorted(unknown)}; known: {sorted(SPEC_KEYS)}")
    terms = spec.get("terms") or []
    if not terms:
        raise ValueError(f"reward spec {name}: no terms")
    seen = set()
    for i, t in enumerate(terms):
        where = f"reward spec {name}, term {i} ({t.get('name')})"
        if not t.get("name") or t["name"] in seen or t["name"] == "total":
            raise ValueError(f"{where}: missing, duplicate or reserved name")
        seen.add(t["name"])
        unknown = set(t) - TERM_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        _check_quantity(where, t.get("quantity"))
        _check_bodies(where, t)
        if t.get("kind") not in KINDS:
            raise ValueError(f"{where}: kind {t.get('kind')!r} not in {KINDS}")
        if "weight" not in t:
            raise ValueError(f"{where}: no weight")
        if t["kind"] in ("exp", "exp_sq") and ("std" in t) == ("scale" in t):
            raise ValueError(f"{where}: give exactly one of std and scale")
        if t["kind"] == "inv" and "scale" not in t:
            raise ValueError(f"{where}: inv needs a scale")
        if t.get("bias") and t["kind"] != "linear":
            raise ValueError(f"{where}: bias is for linear terms only")
        if t.get("window") and t["window"] not in WINDOWS:
            raise ValueError(f"{where}: window {t['window']!r} not in {WINDOWS}")
        for g in t.get("gate") or ():
            if set(g) - GATE_KEYS:
                raise ValueError(f"{where}: unknown gate keys {sorted(set(g) - GATE_KEYS)}")
            _check_quantity(where + " gate", g.get("quantity"))
            _check_bodies(where + " gate", g)
            if "max" not in g:
                raise ValueError(f"{where}: gate without max")
    term = spec.get("termination")
    if term is not None and len(term) != 3:
        raise ValueError(f"reward spec {name}: termination needs [root pos m, object pos m, object rot rad]")
    spec_max_step_reward(spec, 0.02)
