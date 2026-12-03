# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""State representation for the world model.

Simulator state, exactly [qpos | qvel] with positions relative to the env origin (66):

    root_pos 3, root_quat 4 wxyz, joint_pos 20, obj_pos 3, obj_quat 4 |
    root_lin_vel_w 3, root_ang_vel_b 3, joint_vel 20, obj_lin_vel_w 3, obj_ang_vel_b 3

The root is r_mount. SuperMimic-Rep's state has no object, so the object is added here as a second free body. The canonical
features use the world frame, not a heading frame: the table fixes the world, and the hand's x axis has no useful
heading when it points up.

Canonical features (network input, 75):
    root_z 1, rot6d(root) 6, root_lin_vel_w 3, root_ang_vel_b 3, joint_pos 20, joint_vel 20,
    obj_pos in wrist frame 3, rot6d(root^-1 * obj) 6, obj_z 1, rot6d(obj) 6, obj_lin_vel_w 3, obj_ang_vel_b 3

Network output ``delta`` (64) and the integration step (dt = 0.02 s):
    dv 3, dw 3, dqd 20, dvo 3, dwo 3                velocity increments
    dp 3, dth 3, dq 20, dpo 3, dtho 3               position corrections on top of explicit integration
    v' = v + dv    p' = p + dt v' + dp    q' = q * exp(dt w' + dth)    qj' = qj + dt qd' + dq
    and the same for the object. With zero output the model extrapolates at constant velocity; the last layer of the
    dynamics MLP is zero-initialised, so training starts from that prior.

Loss / error normalisation: fixed per-quantity scales on the 64-d error
[dp, rotvec, dv, dw, dq, dqd, dpo, rotveco, dvo, dwo].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from imagidex.kinematics.rotations import (
    quat_apply_inverse,
    quat_conjugate,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    rot6d_from_quat,
    rotvec_from_quat,
)

NJ = 20
NQ = 34
NV = 32
STATE_DIM = NQ + NV
FEAT_DIM = 75
DELTA_DIM = 2 * NV
ACT_DIM = 6 + NJ
DESCRIPTOR_DIM = 36  # distances from 32 basis points to the object, extents 3, mass 1
XI_PHYSICS_DIM = 1 + NJ + 3 + 1  # friction, encoder bias, object COM offset, object mass ratio
XI_DIM = XI_PHYSICS_DIM + DESCRIPTOR_DIM


@dataclass
class StateSpecCfg:
    dt: float = 0.02
    # Hand-set error scales for [root pos m, root rot rad, root lin vel m/s, root ang vel rad/s, joint pos rad, joint vel
    # rad/s, object pos m, object rot rad, object lin vel m/s, object ang vel rad/s]. imagidex-check-parity reports
    # each channel's error against its scale.
    err_scale: tuple[float, ...] = (0.002, 0.01, 0.1, 0.5, 0.01, 1.0, 0.002, 0.02, 0.1, 1.0)
    # Output scales of the dynamics head for [dv, dw, dqd, dvo, dwo, dp, dth, dq, dpo, dtho].
    out_scale: tuple[float, ...] = (0.2, 1.0, 3.0, 0.3, 3.0, 0.005, 0.02, 0.02, 0.003, 0.02)
    # Input feature scales (divide by these), in canonical order.
    in_scale: tuple[float, ...] = (0.2, 1.0, 0.5, 2.0, 1.0, 5.0, 0.1, 1.0, 0.1, 1.0, 0.5, 2.0)
    # xi normalisation: (offset, scale) for friction, encoder bias 20, object COM offset 3, object mass ratio, descriptor.
    xi_offset: tuple[float, ...] = field(default_factory=lambda: (0.95,) + (0.0,) * NJ + (0.0,) * 3 + (1.0,) + (0.0,) * DESCRIPTOR_DIM)
    xi_scale: tuple[float, ...] = field(default_factory=lambda: (0.25,) + (0.01,) * NJ + (0.005,) * 3 + (0.2,) + (1.0,) * DESCRIPTOR_DIM)


def rep(scales: tuple[float, ...], sizes: tuple[int, ...]) -> torch.Tensor:
    return torch.cat([torch.full((n,), float(s)) for s, n in zip(scales, sizes, strict=True)])


class StateSpec:
    def __init__(self, cfg: StateSpecCfg, device, dtype=torch.float32):
        self.cfg = cfg
        self.dt = cfg.dt
        put = lambda t: t.to(device=device, dtype=dtype)  # noqa: E731
        self.err_scale = put(rep(cfg.err_scale, (3, 3, 3, 3, NJ, NJ, 3, 3, 3, 3)))
        self.out_scale = put(rep(cfg.out_scale, (3, 3, NJ, 3, 3, 3, 3, NJ, 3, 3)))
        self.in_scale = put(rep(cfg.in_scale, (1, 6, 3, 3, NJ, NJ, 3, 6, 1, 6, 3, 3)))
        self.xi_offset = put(torch.tensor(cfg.xi_offset))
        self.xi_scale = put(torch.tensor(cfg.xi_scale))

    @staticmethod
    def split(s: torch.Tensor):
        """-> p, q, qj, po, qo, v, w, qd, vo, wo"""
        return (s[..., 0:3], s[..., 3:7], s[..., 7:27], s[..., 27:30], s[..., 30:34],
                s[..., 34:37], s[..., 37:40], s[..., 40:60], s[..., 60:63], s[..., 63:66])

    def canonical(self, s: torch.Tensor) -> torch.Tensor:
        p, q, qj, po, qo, v, w, qd, vo, wo = self.split(s)
        q, qo = quat_normalize(q), quat_normalize(qo)
        po_b = quat_apply_inverse(q, po - p)
        rel = quat_mul(quat_conjugate(q), qo)
        feat = torch.cat([p[..., 2:3], rot6d_from_quat(q), v, w, qj, qd, po_b, rot6d_from_quat(rel), po[..., 2:3],
                          rot6d_from_quat(qo), vo, wo], dim=-1)
        return feat / self.in_scale

    def normalize_xi(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.xi_offset) / self.xi_scale

    def integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Apply the unscaled network output ``delta`` (..., 64) to state ``s`` (..., 66)."""
        d = delta * self.out_scale
        dv, dw, dqd, dvo, dwo = d[..., 0:3], d[..., 3:6], d[..., 6:26], d[..., 26:29], d[..., 29:32]
        dp, dth, dq, dpo, dtho = d[..., 32:35], d[..., 35:38], d[..., 38:58], d[..., 58:61], d[..., 61:64]
        p, q, qj, po, qo, v, w, qd, vo, wo = self.split(s)
        q, qo = quat_normalize(q), quat_normalize(qo)
        v_new, w_new, qd_new, vo_new, wo_new = v + dv, w + dw, qd + dqd, vo + dvo, wo + dwo
        dt = self.dt
        p_new = p + dt * v_new + dp
        q_new = quat_normalize(quat_mul(q, quat_from_rotvec(dt * w_new + dth)))
        qj_new = qj + dt * qd_new + dq
        po_new = po + dt * vo_new + dpo
        qo_new = quat_normalize(quat_mul(qo, quat_from_rotvec(dt * wo_new + dtho)))
        return torch.cat([p_new, q_new, qj_new, po_new, qo_new, v_new, w_new, qd_new, vo_new, wo_new], dim=-1)

    def error_vector(self, s_pred: torch.Tensor, s_true: torch.Tensor) -> torch.Tensor:
        """Normalised 64-d error."""
        p1, q1, qj1, po1, qo1, v1, w1, qd1, vo1, wo1 = self.split(s_pred)
        p2, q2, qj2, po2, qo2, v2, w2, qd2, vo2, wo2 = self.split(s_true)
        rot = rotvec_from_quat(quat_mul(quat_conjugate(quat_normalize(q2)), quat_normalize(q1)))
        roto = rotvec_from_quat(quat_mul(quat_conjugate(quat_normalize(qo2)), quat_normalize(qo1)))
        err = torch.cat([p1 - p2, rot, v1 - v2, w1 - w2, qj1 - qj2, qd1 - qd2, po1 - po2, roto, vo1 - vo2, wo1 - wo2], dim=-1)
        return err / self.err_scale

    def normalized_sq_error(self, s_pred: torch.Tensor, s_true: torch.Tensor) -> torch.Tensor:
        """Mean over dims of the squared normalised error (the reported 'prediction error')."""
        e = self.error_vector(s_pred, s_true)
        return (e * e).mean(-1)
