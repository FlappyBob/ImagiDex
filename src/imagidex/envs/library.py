# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""References as one concatenated library on the GPU, for one object or many.

A clip is either a frozen grasp reference (Hand 2.1 wrist, 50 Hz) or a retargeted reference (beta1 wrist, 60 Hz). Both end
up as the r_mount root the simulator uses, at the 50 Hz control rate, with velocities from finite differences and tracked
bodies from FK. Each world simulates one object for its whole life, so frames are grouped by object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from imagidex.envs.rewards import from_frame, to_frame
from imagidex.hand import KEYPOINT_NAMES, wrist_pose_to_hand21
from imagidex.kinematics.hand_fk import HandKinematics
from imagidex.world_model.heads import ReferenceFrame, RewardTargets
from imagidex.world_model.state_spec import DESCRIPTOR_DIM

DT = 0.02
BASIS_RADIUS = 0.12


@dataclass(frozen=True)
class ClipSource:
    path: str
    object: str


def mount_poses(m: mujoco.MjModel, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = m.body("r_wrist").id
    r = Rotation.from_quat(quat, scalar_first=True) * Rotation.from_quat(m.body_quat[b], scalar_first=True).inv()
    return pos - r.apply(m.body_pos[b]), r.as_quat(scalar_first=True)


def load_clip(path: str) -> dict[str, np.ndarray]:
    """Hand 2.1 wrist, joints and object at DT. Retargeted clips are resampled and moved to the Hand 2.1 wrist frame."""
    r = np.load(path)
    if "wrist_pos" in r.files:
        return {k: r[k] for k in ("wrist_pos", "wrist_quat", "joints", "object_pos", "object_quat")}
    t = r["timestamps_s"] - r["timestamps_s"][0]
    new_t = np.arange(0.0, t[-1], DT)
    interp = lambda x: np.stack([np.interp(new_t, t, x[:, i]) for i in range(x.shape[1])], axis=1)  # noqa: E731
    slerp = lambda q: Slerp(t, Rotation.from_quat(q, scalar_first=True))(new_t).as_quat(scalar_first=True)  # noqa: E731
    wrist_pos, wrist_quat = wrist_pose_to_hand21(interp(r["robot_pos"]), slerp(r["robot_quat"]))
    return {"wrist_pos": wrist_pos, "wrist_quat": wrist_quat, "joints": interp(r["robot_joints"]), "object_pos": interp(r["object_pos"]), "object_quat": slerp(r["object_quat"])}


def world_angular_velocity(quat: np.ndarray) -> np.ndarray:
    """(T, 3) central differences of an orientation sequence, in the world frame."""
    r = Rotation.from_quat(quat, scalar_first=True)
    w = np.zeros((len(quat), 3))
    w[1:-1] = (r[2:] * r[:-2].inv()).as_rotvec() / (2 * DT)
    w[0], w[-1] = w[1], w[-2]
    return w


def object_descriptor(object_dir: Path) -> np.ndarray:
    """What the networks know about an object: distances from fixed basis points to its surface, extents and mass.

    Geometry rather than an ID, so an object left out of training can still be described.
    """
    points = np.load(object_dir / "keypoints.npy")
    n = DESCRIPTOR_DIM - 4
    i = np.arange(n) + 0.5
    z, phi = 1 - 2 * i / n, np.pi * (1 + 5**0.5) * i
    rho = np.sqrt(1 - z**2)
    basis = BASIS_RADIUS * np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)
    bps = np.linalg.norm(basis[:, None] - points[None], axis=2).min(1)
    mass = json.loads((object_dir / "properties.json").read_text())["mass_kg"]
    return np.concatenate([bps / 0.1, np.ptp(points, axis=0) / 0.1, [mass / 0.1]]).astype(np.float32)


@dataclass
class RefState:
    root_pos: torch.Tensor
    root_quat: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    root_lin_vel: torch.Tensor
    root_ang_vel: torch.Tensor  # world
    obj_pos: torch.Tensor
    obj_quat: torch.Tensor
    obj_lin_vel: torch.Tensor
    obj_ang_vel: torch.Tensor  # world


class MotionLibrary:
    """``hold_frames`` repeats each clip's last frame at rest after it, as the single-teacher recipe does; ``goal_window_frames`` before the clip
    end and the hold make up the window in which the reward compares the state with that last frame."""

    def __init__(self, clips: list[ClipSource], object_names: list[str], hand_model: mujoco.MjModel, fk: HandKinematics, device,
                 keypoints: np.ndarray, bin_frames: int = 50, z_offset: float = 0.0, hold_frames: int = 0, goal_window_frames: int = 50):
        self.device = torch.device(device)
        self.bin_frames = bin_frames
        self.names = [Path(c.path).stem for c in clips]
        self.object_names = object_names
        self.clip_object = torch.tensor([object_names.index(c.object) for c in clips], device=self.device)
        keys = ("root_pos", "root_quat", "joints", "joint_vel", "root_lin_vel", "root_ang_vel", "obj_pos", "obj_quat", "obj_lin_vel", "obj_ang_vel")
        columns: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        lengths, motion_lengths = [], []
        lift = np.array([0.0, 0.0, z_offset])
        for clip in clips:
            r = load_clip(clip.path)
            root_pos, root_quat = mount_poses(hand_model, r["wrist_pos"] + lift, r["wrist_quat"])
            obj_pos = r["object_pos"] + lift
            for key, value in (("root_pos", root_pos), ("root_quat", root_quat), ("joints", r["joints"]), ("joint_vel", np.gradient(r["joints"], DT, axis=0)),
                               ("root_lin_vel", np.gradient(root_pos, DT, axis=0)), ("root_ang_vel", world_angular_velocity(root_quat)), ("obj_pos", obj_pos),
                               ("obj_quat", r["object_quat"]), ("obj_lin_vel", np.gradient(obj_pos, DT, axis=0)), ("obj_ang_vel", world_angular_velocity(r["object_quat"]))):
                hold = np.zeros_like(value[-1:]) if key.endswith("vel") else value[-1:]
                columns[key].append(np.concatenate([value, np.repeat(hold, hold_frames, axis=0)]))
            motion_lengths.append(len(root_pos))
            lengths.append(len(root_pos) + hold_frames)

        t = lambda key: torch.as_tensor(np.concatenate(columns[key]), dtype=torch.float32, device=self.device)  # noqa: E731
        self.root_pos, self.root_quat, self.joint_pos, self.joint_vel = t("root_pos"), t("root_quat"), t("joints"), t("joint_vel")
        self.root_lin_vel, self.root_ang_vel, self.obj_pos, self.obj_quat = t("root_lin_vel"), t("root_ang_vel"), t("obj_pos"), t("obj_quat")
        self.obj_lin_vel, self.obj_ang_vel = t("obj_lin_vel"), t("obj_ang_vel")
        self.num_frames = self.joint_pos.shape[0]
        self.num_clips = len(lengths)
        self.clip_len = torch.tensor(lengths, device=self.device)
        self.clip_start = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device), self.clip_len.cumsum(0)[:-1]])
        self.frame_clip = torch.repeat_interleave(torch.arange(self.num_clips, device=self.device), self.clip_len)

        ang_b = torch.as_tensor(np.concatenate([Rotation.from_quat(q, scalar_first=True).inv().apply(w) for q, w in zip(columns["root_quat"], columns["root_ang_vel"], strict=True)]),
                                dtype=torch.float32, device=self.device)
        qpos = torch.cat([self.root_pos, self.root_quat, self.joint_pos], dim=-1)
        qvel = torch.cat([self.root_lin_vel, ang_b, self.joint_vel], dim=-1)
        idx = fk.body_indices(KEYPOINT_NAMES)
        parts = [fk(qpos[i:i + 4096], qvel[i:i + 4096]) for i in range(0, self.num_frames, 4096)]
        self.body_pos, self.body_quat = (torch.cat([p[k][:, idx] for p in parts]) for k in ("pos", "quat"))
        self.body_lin_vel, self.body_ang_vel = (torch.cat([p[k][:, idx] for p in parts]) for k in ("lin_vel", "ang_vel"))

        motion_len = torch.tensor(motion_lengths, device=self.device)
        local = torch.arange(self.num_frames, device=self.device) - self.clip_start[self.frame_clip]
        self.frame_object = self.clip_object[self.frame_clip]
        self.in_hold = (local >= motion_len[self.frame_clip]).float()
        self.in_goal_window = (local >= motion_len[self.frame_clip] - goal_window_frames).float()
        self.default_joint_pos = self.joint_pos[self.in_hold == 0].mean(0)  # the action offset, independent of the hold
        goal = self.clip_start + motion_len - 1
        kp_local = torch.as_tensor(keypoints, dtype=torch.float32, device=self.device)
        goal_kp = from_frame(self.obj_pos[goal], self.obj_quat[goal], kp_local[self.clip_object])
        self.targets = RewardTargets(kp_local, to_frame(self.body_pos[goal, 0], self.body_quat[goal, 0], goal_kp),
                                     to_frame(self.obj_pos[goal], self.obj_quat[goal], self.body_pos[goal]))

        bins_per_clip = (self.clip_len + bin_frames - 1) // bin_frames
        self.clip_bin_offset = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device), bins_per_clip.cumsum(0)[:-1]])
        self.num_bins = int(bins_per_clip.sum())
        bin_clip = torch.repeat_interleave(torch.arange(self.num_clips, device=self.device), bins_per_clip)
        local = torch.arange(self.num_bins, device=self.device) - self.clip_bin_offset[bin_clip]
        self.bin_start = self.clip_start[bin_clip] + local * bin_frames
        self.bin_end = torch.minimum(self.bin_start + bin_frames, self.clip_start[bin_clip] + self.clip_len[bin_clip])
        self.bin_object = self.clip_object[bin_clip]

    def ref(self, frame: torch.Tensor) -> RefState:
        return RefState(self.root_pos[frame], self.root_quat[frame], self.joint_pos[frame], self.joint_vel[frame], self.root_lin_vel[frame], self.root_ang_vel[frame],
                        self.obj_pos[frame], self.obj_quat[frame], self.obj_lin_vel[frame], self.obj_ang_vel[frame])

    def reference_frame(self, frame: torch.Tensor) -> ReferenceFrame:
        return ReferenceFrame(self.body_pos[frame], self.body_quat[frame], self.body_lin_vel[frame], self.body_ang_vel[frame],
                              self.root_pos[frame], self.root_quat[frame], self.obj_pos[frame], self.obj_quat[frame], self.joint_pos[frame],
                              self.frame_object[frame], self.frame_clip[frame], self.in_goal_window[frame], self.in_hold[frame])

    def bin_of_frame(self, frame: torch.Tensor) -> torch.Tensor:
        clip = self.frame_clip[frame]
        return self.clip_bin_offset[clip] + (frame - self.clip_start[clip]) // self.bin_frames

    def last_frame_of(self, frame: torch.Tensor) -> torch.Tensor:
        clip = self.frame_clip[frame]
        return self.clip_start[clip] + self.clip_len[clip] - 1

    def window_frames(self, frame: torch.Tensor, k: int) -> torch.Tensor:
        """(..., k) frames frame..frame+k-1, clamped at the clip end."""
        return torch.minimum(frame[..., None] + torch.arange(k, device=self.device), self.last_frame_of(frame)[..., None])

    def goal_window(self, frame: torch.Tensor, k: int) -> dict[str, torch.Tensor]:
        idx = self.window_frames(frame, k)
        return {"jp": self.joint_pos[idx], "jv": self.joint_vel[idx], "root_pos": self.root_pos[idx], "root_quat": self.root_quat[idx],
                "obj_pos": self.obj_pos[idx], "obj_quat": self.obj_quat[idx]}

    def summary(self) -> str:
        return f"MotionLibrary: {self.num_clips} clips, {len(self.object_names)} objects, {self.num_frames} frames ({self.num_frames * DT / 60:.1f} min), {self.num_bins} bins on {self.device}"
