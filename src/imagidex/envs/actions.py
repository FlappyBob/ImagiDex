# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""26-d action: a wrist step relative to the current wrist, and absolute finger position targets.

The clean action stays in ``raw_action``; Gaussian noise is added only to the executed target, as in SuperMimic-Rep's
environment, and ``executed_raw`` exposes ``a + eps`` for the replay buffer.

The wrist step is relative to the root pose at the start of the control step, so the next state depends on the current
state and the action alone and the world model needs no extra state.

With ``residual=True`` (PPO only) the action is a correction on top of the reference of the step's target frame, as in
the single-teacher recipe (imagidex.envs.rewards): the wrist moves to the reference pose plus the step, the finger targets are the
reference joint angles plus ``a * scale``. A zero action then plays the reference back. The mocap target moves linearly across the substeps:
a target held for the whole step makes the stiff weld move in 20 ms jerks that shake the object out of the fingers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from imagidex.kinematics.rotations import quat_apply, quat_conjugate, quat_from_rotvec, quat_mul, quat_normalize, rotvec_from_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class GraspAction(ActionTerm):
    cfg: GraspActionCfg

    def __init__(self, cfg: GraspActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        robot = self._entity
        n, device = self.num_envs, self.device
        self._raw = torch.zeros(n, 26, device=device)
        self._executed = torch.zeros(n, 26, device=device)
        self.noise_std = float(cfg.noise_std)
        self._joint_ids = torch.arange(20, device=device)
        mj = env.sim.mj_model
        self.command = env.command_manager.get_term(cfg.command_name)
        self.offset = self.command.library.default_joint_pos
        # BeyondMimic's rule, 0.25 effort / kp, capped: the soft MCP flexion would otherwise get more than a radian.
        kp, effort = mj.actuator_gainprm[:, 0], mj.actuator_forcerange[:, 1]
        self.scale = torch.as_tensor(0.25 * effort / kp, dtype=torch.float32, device=device).clamp_max(cfg.finger_scale_max)
        self._targets = self.offset.expand(n, 20).clone()
        self.mocap_id = int(mj.body("robot/wrist_target").mocapid[0])
        self.root_q = robot.indexing.free_joint_q_adr
        self._start_pos = torch.zeros(n, 3, device=device)
        self._start_quat = torch.zeros(n, 4, device=device)
        self._delta_pos = torch.zeros(n, 3, device=device)
        self._delta_rot = torch.zeros(n, 3, device=device)
        self._substep = 0
        # The arm carries the hand: an upward force at the root cancels its weight, so a zero wrist action holds still.
        ids = [i for i in range(mj.nbody) if (mj.body(i).name or "").startswith("robot/")]
        self._weight = float(sum(mj.body_mass[i] for i in ids)) * 9.81
        self._root_body = int(mj.body("robot/r_mount").id)

    @property
    def action_dim(self) -> int:
        return 26

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    @property
    def executed_raw(self) -> torch.Tensor:
        return self._executed

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        self._executed = actions + self.noise_std * torch.randn_like(actions) if self.noise_std > 0 else actions.clone()
        data = self._env.sim.data
        pose = data.qpos[:, self.root_q]
        self._start_pos, self._start_quat = pose[:, 0:3].clone(), pose[:, 3:7].clone()
        self._delta_pos = quat_apply(self._start_quat, self._executed[:, 0:3] * self.cfg.wrist_pos_scale)
        self._delta_rot = self._executed[:, 3:6] * self.cfg.wrist_rot_scale
        if self.cfg.residual:
            # Reference of the frame this step targets (rewards and terminations compare the next state with it).
            ref = self.command.library.ref(self.command.frame)
            origin = self._env.scene.env_origins
            q = quat_normalize(self._start_quat)
            self._delta_pos = self._delta_pos + (ref.root_pos + origin - self._start_pos)
            self._delta_rot = self._delta_rot + rotvec_from_quat(quat_mul(quat_conjugate(q), ref.root_quat))
            self._targets = self._executed[:, 6:] * self.scale + ref.joint_pos
        else:
            self._targets = self._executed[:, 6:] * self.scale + self.offset
        self._substep = 0

    def apply_actions(self) -> None:
        self._substep += 1
        w = self._substep / self._env.cfg.decimation
        data = self._env.sim.data
        data.mocap_pos[:, self.mocap_id] = self._start_pos + w * self._delta_pos
        data.mocap_quat[:, self.mocap_id] = quat_normalize(quat_mul(self._start_quat, quat_from_rotvec(w * self._delta_rot)))
        data.xfrc_applied[:, self._root_body, 2] = self._weight
        self._entity.set_joint_position_target(self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._raw[env_ids] = 0.0
        self._executed[env_ids] = 0.0


@dataclass(kw_only=True)
class GraspActionCfg(ActionTermCfg):
    command_name: str = "reference"
    finger_scale_max: float = 0.5  # rad at action 1
    wrist_pos_scale: float = 0.01  # m per control step at action 1, in the wrist frame
    wrist_rot_scale: float = 0.05  # rad per control step at action 1, in the wrist frame
    noise_std: float = 0.1
    residual: bool = False  # action = correction on the reference of the target frame (see module docstring)

    def build(self, env: ManagerBasedRlEnv) -> GraspAction:
        return GraspAction(self, env)
