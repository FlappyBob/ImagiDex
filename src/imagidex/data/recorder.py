# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""mjlab RecorderTerm that streams simulator transitions into a ReplayBuffer.

* ``record_post_reset(ids)``  fresh episode start: remember s_0, xi, target frame.
* ``record_post_step()``      for envs that did not reset: write row (s_t, a_t, a_exec, xi, r, ...), then remember s_{t+1}.
* ``record_pre_reset(ids)``   terminal step: write the last transition row (its ``done`` is the termination label of
                              s_{T+1}) plus a terminal row holding s_{T+1} as the last window target, with no labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

from imagidex.data.replay_buffer import ReplayBuffer
from imagidex.envs.context import SimContext
from imagidex.world_model.state_spec import ACT_DIM, STATE_DIM, XI_DIM

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class ReplayRecorder(RecorderTerm):
    def __init__(self, cfg: ReplayRecorderCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.ctx = SimContext(env)
        self.command_name = p.get("command_name", "reference")
        self.action_name = p.get("action_name", "grasp")
        n = env.num_envs
        self.buffer = ReplayBuffer(n, int(p["capacity"]), STATE_DIM, ACT_DIM, XI_DIM, env.device)
        self.prev_s = torch.zeros(n, STATE_DIM, device=env.device)
        self.prev_xi = torch.zeros(n, XI_DIM, device=env.device)
        self.prev_frame = torch.zeros(n, dtype=torch.long, device=env.device)
        self.prev_clip = torch.zeros(n, dtype=torch.long, device=env.device)
        self.ep_start = torch.ones(n, dtype=torch.bool, device=env.device)
        self.enabled = True

    @property
    def command(self):
        return self._env.command_manager.get_term(self.command_name)

    @property
    def action_term(self):
        return self._env.action_manager.get_term(self.action_name)

    def _remember(self, ids: torch.Tensor) -> None:
        cmd = self.command
        self.prev_s[ids] = cmd.state()[ids]
        self.prev_xi[ids] = self.ctx.read()[ids]
        self.prev_frame[ids] = cmd.frame[ids]
        self.prev_clip[ids] = cmd.library.frame_clip[cmd.frame[ids]]

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        if not self.enabled:
            return
        self._remember(env_ids)
        self.ep_start[env_ids] = True

    def _write_rows(self, ids: torch.Tensor, done_next: torch.Tensor) -> None:
        env = self._env
        self.buffer.add(ids, s=self.prev_s[ids], a=env.action_manager.action[ids], a_exec=self.action_term.executed_raw[ids],
                        xi=self.prev_xi[ids], r=env.reward_buf[ids], done=done_next, frame=self.prev_frame[ids],
                        clip=self.prev_clip[ids], terminal=torch.zeros_like(done_next, dtype=torch.bool), ep_start=self.ep_start[ids])
        self.ep_start[ids] = False

    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0:
            return
        env = self._env
        self._write_rows(env_ids, env.reset_terminated[env_ids].float())
        cmd = self.command
        n = env_ids.numel()
        zeros_a = torch.zeros(n, ACT_DIM, device=env.device)
        self.buffer.add(env_ids, s=cmd.state()[env_ids], a=zeros_a, a_exec=zeros_a, xi=self.prev_xi[env_ids],
                        r=torch.zeros(n, device=env.device), done=torch.zeros(n, device=env.device), frame=cmd.frame[env_ids],
                        clip=cmd.library.frame_clip[cmd.frame[env_ids]], terminal=torch.ones(n, dtype=torch.bool, device=env.device),
                        ep_start=torch.zeros(n, dtype=torch.bool, device=env.device))
        self.buffer.end_episode(env_ids)

    def record_post_step(self) -> None:
        if not self.enabled:
            return
        env = self._env
        ids = (~env.reset_buf).nonzero().squeeze(-1)
        if ids.numel() == 0:
            return
        self._write_rows(ids, torch.zeros(ids.numel(), device=env.device))
        self._remember(ids)


@dataclass
class ReplayRecorderCfg(RecorderTermCfg):
    func: type = ReplayRecorder
    params: dict = field(default_factory=lambda: {"capacity": 1000})
