# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Analytic heads of the world model: observation, goal, reward and termination features.

Everything here is a pure differentiable function of the 66-d state, the previous clean action, the context ``xi`` and
the reference frame, so the same code serves the simulator-side checks and the imagined rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from imagidex.envs.rewards import REWARD_TERM_NAMES, TERMINATION_THRESHOLDS, GraspRewardCfg, grasp_reward_terms, termination_features
from imagidex.hand import KEYPOINT_NAMES
from imagidex.kinematics.hand_fk import HandKinematics
from imagidex.kinematics.rotations import (
    matrix_from_quat,
    projected_gravity,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    rot6d_from_quat,
)
from imagidex.world_model.state_spec import NQ, StateSpec

# Term layout of the ``policy`` observation group (order matters: term-major history).
OBS_TERMS = (("joint_pos", 20), ("joint_vel", 20), ("root_lin_vel", 3), ("root_ang_vel", 3), ("projected_gravity", 3),
             ("object_pos", 3), ("object_rot", 6), ("actions", 26))
OBS_DIM = sum(d for _, d in OBS_TERMS)
# Sensor noise (uniform half-widths) in observation order. Object pose noise stands in for vision.
OBS_NOISE_HALF = torch.tensor([0.01] * 20 + [0.5] * 20 + [0.1] * 3 + [0.2] * 3 + [0.05] * 3 + [0.003] * 3 + [0.03] * 6 + [0.0] * 26)
GOAL_FRAME_DIM = 58  # joint pos 20, joint vel 20, root pos 3, root ori 6, object pos 3, object ori 6


def analytic_observation(s: torch.Tensor, prev_action: torch.Tensor, xi: torch.Tensor, q0: torch.Tensor) -> torch.Tensor:
    """Noise-free observation from state and context. ``xi[..., 1:21]`` is the encoder bias."""
    p, q, qj, po, qo, v, w, qd, _, _ = StateSpec.split(s)
    bias = xi[..., 1:21]
    return torch.cat([qj + bias - q0, qd, quat_apply_inverse(q, v), w, projected_gravity(q), quat_apply_inverse(q, po - p),
                      rot6d_from_quat(quat_mul(quat_conjugate(q), qo)), prev_action], dim=-1)


def flatten_history_term_major(hist: torch.Tensor) -> torch.Tensor:
    """(H, N, OBS_DIM) oldest to newest -> (N, H * OBS_DIM) in mjlab's term-major layout."""
    H, N, _ = hist.shape
    chunks, start = [], 0
    for _, d in OBS_TERMS:
        chunks.append(hist[:, :, start : start + d].permute(1, 0, 2).reshape(N, H * d))
        start += d
    return torch.cat(chunks, dim=-1)


def goal_observation(jp: torch.Tensor, jv: torch.Tensor, ref_root_pos: torch.Tensor, ref_root_quat: torch.Tensor,
                     ref_obj_pos: torch.Tensor, ref_obj_quat: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor,
                     obj_pos: torch.Tensor, obj_quat: torch.Tensor, descriptor: torch.Tensor, u: torch.Tensor | None = None,
                     noise_half: tuple[float, float] = (0.003, 0.03)) -> torch.Tensor:
    """Reference window (N, K, ·) relative to the current root and object (N, ·) -> (N, K * 58 + D), frame-major.

    Each frame: reference joint pos, joint vel, reference root in the root frame, reference object relative to the
    object. The object descriptor comes last. ``u`` ~ U[0, 1) of shape (N, K, 18) adds sensor noise to the relative parts.
    """
    K = jp.shape[1]
    rq, oq = root_quat[:, None].expand(-1, K, -1), obj_quat[:, None].expand(-1, K, -1)
    d_root = quat_apply_inverse(rq, ref_root_pos - root_pos[:, None])
    d_obj = quat_apply_inverse(rq, ref_obj_pos - obj_pos[:, None])
    o_root = matrix_from_quat(quat_mul(quat_conjugate(rq), ref_root_quat))[..., :2].reshape(jp.shape[0], K, 6)
    o_obj = matrix_from_quat(quat_mul(quat_conjugate(oq), ref_obj_quat))[..., :2].reshape(jp.shape[0], K, 6)
    rel = torch.cat([d_root, o_root, d_obj, o_obj], dim=-1)
    if u is not None:
        half = torch.tensor([noise_half[0]] * 3 + [noise_half[1]] * 6 + [noise_half[0]] * 3 + [noise_half[1]] * 6, device=u.device)
        rel = rel + (u * 2 - 1) * half
    return torch.cat([torch.cat([jp, jv, rel], dim=-1).reshape(jp.shape[0], -1), descriptor], dim=-1)


@dataclass
class ReferenceFrame:
    """Reference quantities of one target frame for a batch."""

    body_pos: torch.Tensor  # (N, B, 3)
    body_quat: torch.Tensor
    body_lin_vel: torch.Tensor
    body_ang_vel: torch.Tensor
    root_pos: torch.Tensor  # (N, 3)
    root_quat: torch.Tensor
    obj_pos: torch.Tensor
    obj_quat: torch.Tensor
    joint_pos: torch.Tensor  # (N, 20)
    object_id: torch.Tensor  # (N,) long
    clip_id: torch.Tensor  # (N,) long
    goal_window: torch.Tensor  # (N,) 1 in the clip's last second and the hold
    in_hold: torch.Tensor  # (N,) 1 in the hold after the clip


@dataclass
class RewardTargets:
    """Per-object keypoints and per-clip goals that a ReferenceFrame indexes into."""

    keypoints: torch.Tensor  # (O, K, 3) object frame
    goal_keypoints_in_wrist: torch.Tensor  # (C, K, 3) at each clip's last frame
    goal_hand_in_object: torch.Tensor  # (C, B, 3) tracked bodies at each clip's last frame


class AnalyticHeads:
    """Reward and termination features from the predicted state, through differentiable FK."""

    def __init__(self, fk: HandKinematics, joint_limits: torch.Tensor, targets: RewardTargets, reward_cfg: GraspRewardCfg | None = None):
        self.fk = fk
        self.tracked_idx = fk.body_indices(KEYPOINT_NAMES)
        self.tip_rows = [i for i, n in enumerate(KEYPOINT_NAMES) if n.endswith("_tip")]
        self.joint_limits = joint_limits
        self.targets = targets
        self.reward_cfg = reward_cfg or GraspRewardCfg()
        # The simulator's too_far termination and the failure term both read these.
        self.thresholds = torch.tensor(self.reward_cfg.termination or TERMINATION_THRESHOLDS, device=fk.device)
        # Keys of reward() besides 'total', in the order imagination logs them.
        spec = self.reward_cfg.spec
        self.term_names = tuple(t["name"] for t in spec["terms"]) if spec else REWARD_TERM_NAMES

    def robot_bodies(self, s: torch.Tensor) -> dict[str, torch.Tensor]:
        p_q = s[..., :27]
        v = s[..., NQ:NQ + 26]
        out = self.fk(p_q, v)
        idx = self.tracked_idx
        return {k: out[k][..., idx, :] for k in ("pos", "quat", "lin_vel", "ang_vel")}

    def reward(self, s_next: torch.Tensor, action: torch.Tensor, prev_action: torch.Tensor, ref: ReferenceFrame, bodies=None,
               failed: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Reward r_{t+1} of reaching s_next under target frame g_t. Returns a dict with 'total'.

        ``failed`` defaults to the simulator's failure test on s_next; imagination passes the termination head's
        probability instead, so the failure penalty has a gradient. With a reward spec (bench) the spec's terms replace ours.
        """
        b = bodies if bodies is not None else self.robot_bodies(s_next)
        if failed is None:
            failed = (self.termination_features(s_next, ref) > self.thresholds).any(-1).float()
        if self.reward_cfg.spec:
            from imagidex.envs.reward_spec import spec_reward_terms

            return spec_reward_terms(self, s_next, action, prev_action, ref, b, failed)
        t = self.targets
        return grasp_reward_terms(
            body_pos=b["pos"], body_quat=b["quat"], tip_rows=self.tip_rows, obj_pos=s_next[..., 27:30], obj_quat=s_next[..., 30:34],
            joint_pos=s_next[..., 7:27], joint_vel=s_next[..., NQ + 6:NQ + 26],
            ref_body_pos=ref.body_pos, ref_body_quat=ref.body_quat, ref_obj_pos=ref.obj_pos, ref_obj_quat=ref.obj_quat, ref_joint_pos=ref.joint_pos,
            keypoints=t.keypoints[ref.object_id], goal_keypoints_in_wrist=t.goal_keypoints_in_wrist[ref.clip_id],
            goal_hand_in_object=t.goal_hand_in_object[ref.clip_id], goal_window=ref.goal_window, in_hold=ref.in_hold, failed=failed,
            action=action, prev_action=prev_action, cfg=self.reward_cfg,
        )

    @staticmethod
    def termination_features(s: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
        return termination_features(s[..., 0:3], s[..., 27:30], s[..., 30:34], ref.root_pos, ref.obj_pos, ref.obj_quat)

    @staticmethod
    def tracking_error_features(s: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
        """Critic-only: root and object position errors in the world, in decimetres. (N, 6)"""
        return torch.cat([s[..., 0:3] - ref.root_pos, s[..., 27:30] - ref.obj_pos], dim=-1) / 0.1
