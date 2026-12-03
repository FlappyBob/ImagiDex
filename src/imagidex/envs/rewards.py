# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Tracking reward in torch, shared by the simulator and the imagined rollouts.

Terms, weights and scales follow our single-teacher tracking recipe, first written for Isaac Lab: object keypoints in the wrist frame and in the world, fingertips in the object
frame, finger joints and wrist position, each exp(-distance / std) with the distance not squared. In the last second of
a clip and the hold after it, the object keypoints in the wrist frame are compared with the clip's last frame (RMS) and
so are the hand points in the object frame (worst point), and the hold pays a bonus while both pass the per-sample check.
Action rate, joint velocity and failure are penalized. Rewards are already weighted and multiplied by ``dt``, as Isaac
Lab does; our control step is 20 ms against the original 33 ms, so its 30-row windows become 1 s here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from imagidex.kinematics.rotations import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul

TERMINATION_THRESHOLDS = (0.05, 0.05, 0.8)  # root position m, object position m, object rotation rad


@dataclass
class GraspRewardCfg:
    std_object_rel: float = 0.02
    std_object_world: float = 0.03
    std_fingertips: float = 0.02
    std_joints: float = 0.2
    std_wrist: float = 0.03
    std_goal_object: float = 0.01
    std_goal_hand: float = 0.015
    success_object_rms: float = 0.012
    success_hand_max: float = 0.013
    w_object_rel: float = 3.0
    w_object_world: float = 1.0
    w_fingertips: float = 1.5
    w_joints: float = 0.5
    w_wrist: float = 0.5
    w_goal_object: float = 4.0
    w_goal_hand: float = 2.0
    w_goal_success: float = 5.0
    w_action_rate: float = -0.05
    w_joint_vel: float = -1.0e-3
    w_failure: float = -50.0
    dt: float = 0.02
    # a reward spec (imagidex.envs.reward_spec) replaces every term above, and
    # termination replaces TERMINATION_THRESHOLDS (root pos m, object pos m, object rot rad). None keeps ours.
    spec: dict | None = None
    termination: tuple[float, float, float] | None = None

    @property
    def max_step_reward(self) -> float:
        """Largest step reward outside the goal window; returns are reported relative to it."""
        if self.spec:
            from imagidex.envs.reward_spec import spec_max_step_reward

            return spec_max_step_reward(self.spec, self.dt)
        return self.dt * (self.w_object_rel + self.w_object_world + self.w_fingertips + self.w_joints + self.w_wrist)


REWARD_TERM_NAMES = ("object_rel", "object_world", "fingertips", "joints", "wrist", "goal_object", "goal_hand", "goal_success",
                     "action_rate", "joint_vel", "failure")


def quat_box_minus(q1: torch.Tensor, q2: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """Axis-angle of q1 * q2^-1 with a finite gradient at zero angle."""
    quat = quat_mul(q1, quat_conjugate(q2))
    quat = quat * (1.0 - 2.0 * (quat[..., 0:1] < 0.0))
    mag = torch.linalg.norm(quat[..., 1:] + 1.0e-12, dim=-1)
    half_angle = torch.atan2(mag, quat[..., 0])
    angle = 2.0 * half_angle
    large = angle.abs() > eps
    safe_angle = torch.where(large, angle, torch.ones_like(angle))
    sin_half_over_angle = torch.where(large, torch.sin(half_angle) / safe_angle, 0.5 - angle * angle / 48)
    return quat[..., 1:4] / sin_half_over_angle.unsqueeze(-1)


def sq_quat_err(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Squared geodesic angle between quaternions, smooth at zero."""
    v = quat_box_minus(q1, q2)
    return (v * v).sum(-1)


def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Euclidean distance over the last axis, with a finite gradient at zero."""
    return torch.sqrt(((a - b) ** 2).sum(-1) + 1.0e-10)


def to_frame(pos: torch.Tensor, quat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Points (..., P, 3) expressed in the frame at pos (..., 3), quat (..., 4)."""
    q = quat[..., None, :].expand(*points.shape[:-1], 4)
    return quat_apply_inverse(q, points - pos[..., None, :])


def from_frame(pos: torch.Tensor, quat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Points (..., P, 3) given in the frame at pos, quat, expressed in the world."""
    q = quat[..., None, :].expand(*points.shape[:-1], 4)
    return quat_apply(q, points) + pos[..., None, :]


def grasp_reward_terms(
    *,
    body_pos: torch.Tensor,  # (N, B, 3) world, body 0 is r_wrist
    body_quat: torch.Tensor,
    tip_rows: list[int],  # the five fingertips among the B bodies
    obj_pos: torch.Tensor,  # (N, 3)
    obj_quat: torch.Tensor,
    joint_pos: torch.Tensor,  # (N, 20)
    joint_vel: torch.Tensor,
    ref_body_pos: torch.Tensor,
    ref_body_quat: torch.Tensor,
    ref_obj_pos: torch.Tensor,
    ref_obj_quat: torch.Tensor,
    ref_joint_pos: torch.Tensor,
    keypoints: torch.Tensor,  # (N, K, 3) object frame
    goal_keypoints_in_wrist: torch.Tensor,  # (N, K, 3) at the clip's last frame
    goal_hand_in_object: torch.Tensor,  # (N, B, 3) at the clip's last frame
    goal_window: torch.Tensor,  # (N,) 1 in the clip's last second and the hold
    in_hold: torch.Tensor,  # (N,) 1 in the hold
    failed: torch.Tensor,  # (N,) 1 on failure in the simulator, the predicted termination probability in imagination
    action: torch.Tensor,
    prev_action: torch.Tensor,
    cfg: GraspRewardCfg,
) -> dict[str, torch.Tensor]:
    """Per-term weighted, dt-scaled rewards (N,) plus 'total'."""
    wp, wq = body_pos[..., 0, :], body_quat[..., 0, :]
    rp, rq = ref_body_pos[..., 0, :], ref_body_quat[..., 0, :]
    kp = from_frame(obj_pos, obj_quat, keypoints)
    ref_kp = from_frame(ref_obj_pos, ref_obj_quat, keypoints)
    kp_in_wrist = to_frame(wp, wq, kp)

    e_object_rel = distance(kp_in_wrist, to_frame(rp, rq, ref_kp)).mean(-1)
    e_object_world = distance(kp, ref_kp).mean(-1)
    e_tips = distance(to_frame(obj_pos, obj_quat, body_pos[..., tip_rows, :]), to_frame(ref_obj_pos, ref_obj_quat, ref_body_pos[..., tip_rows, :])).mean(-1)
    e_joints = (joint_pos - ref_joint_pos).abs().mean(-1)
    e_wrist = distance(wp, rp)
    goal_object_rms = torch.sqrt(((kp_in_wrist - goal_keypoints_in_wrist) ** 2).sum(-1).mean(-1) + 1.0e-10)
    goal_hand_max = distance(to_frame(obj_pos, obj_quat, body_pos), goal_hand_in_object).amax(-1)
    success = in_hold * (goal_object_rms < cfg.success_object_rms) * (goal_hand_max <= cfg.success_hand_max)

    dt = cfg.dt
    terms = {
        "object_rel": dt * cfg.w_object_rel * torch.exp(-e_object_rel / cfg.std_object_rel),
        "object_world": dt * cfg.w_object_world * torch.exp(-e_object_world / cfg.std_object_world),
        "fingertips": dt * cfg.w_fingertips * torch.exp(-e_tips / cfg.std_fingertips),
        "joints": dt * cfg.w_joints * torch.exp(-e_joints / cfg.std_joints),
        "wrist": dt * cfg.w_wrist * torch.exp(-e_wrist / cfg.std_wrist),
        "goal_object": dt * cfg.w_goal_object * goal_window * torch.exp(-goal_object_rms / cfg.std_goal_object),
        "goal_hand": dt * cfg.w_goal_hand * goal_window * torch.exp(-goal_hand_max / cfg.std_goal_hand),
        "goal_success": dt * cfg.w_goal_success * success,
        "action_rate": dt * cfg.w_action_rate * ((action - prev_action) ** 2).sum(-1),
        "joint_vel": dt * cfg.w_joint_vel * (joint_vel**2).sum(-1),
        "failure": dt * cfg.w_failure * failed,
    }
    total = terms[REWARD_TERM_NAMES[0]]
    for name in REWARD_TERM_NAMES[1:]:
        total = total + terms[name]
    terms["total"] = total
    return terms


def termination_features(root_pos: torch.Tensor, obj_pos: torch.Tensor, obj_quat: torch.Tensor, ref_root_pos: torch.Tensor,
                         ref_obj_pos: torch.Tensor, ref_obj_quat: torch.Tensor) -> torch.Tensor:
    """(N, 3): root position error, object position error, object rotation error. Smooth at zero."""
    root = torch.sqrt(((root_pos - ref_root_pos) ** 2).sum(-1) + 1.0e-10)
    obj = torch.sqrt(((obj_pos - ref_obj_pos) ** 2).sum(-1) + 1.0e-10)
    rot = torch.sqrt(sq_quat_err(obj_quat, ref_obj_quat) + 1.0e-10)
    return torch.stack([root, obj, rot], dim=-1)
