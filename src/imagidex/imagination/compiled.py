# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""A whole imagined step as one compiled call.

Observation history -> policy -> world-model step, reward, termination and survival -> next noisy observation history,
next goal and critic features. Frame-only goal inputs and the uniform noise samples are prepared outside, so the graph has
static shapes and no random-number generation.
"""

from __future__ import annotations

import torch

from imagidex.world_model.heads import OBS_NOISE_HALF, ReferenceFrame, analytic_observation, flatten_history_term_major, goal_observation
from imagidex.world_model.state_spec import XI_PHYSICS_DIM
from imagidex.world_model.world_model import WorldModel


class ImagRolloutStep:
    def __init__(self, wm: WorldModel, policy: torch.nn.Module, default_joint_pos: torch.Tensor, compile_mode: str | None = None):
        self.wm, self.policy, self.q0 = wm, policy, default_joint_pos
        self.noise_half = OBS_NOISE_HALF.to(default_joint_pos.device)
        self._fn = self._step
        self.cudagraphs = compile_mode == "reduce-overhead"
        if compile_mode:
            self._fn = torch.compile(self._step, mode=None if compile_mode == "default" else compile_mode, dynamic=False)

    def begin_rollout(self) -> None:
        """CUDA-graph outputs of the previous rollout may be overwritten from here on."""
        if self.cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()

    def _step(self, s, a_prev, hist, goal, c, xi, ref_t, u_obs, g_next, ref_next, u_goal):
        wm = self.wm
        ref = ReferenceFrame(*ref_t)
        a = self.policy(flatten_history_term_major(hist), goal)
        s_next, dis = wm.step_dis(s, a, xi)
        bodies = wm.heads.robot_bodies(s_next)
        d = torch.sigmoid(wm.term_head(wm.heads.termination_features(s_next, ref)))
        terms = wm.heads.reward(s_next, a, a_prev, ref, bodies, failed=d)
        r = terms["total"] - wm.cfg.disagree_coef * dis if wm.cfg.disagree_coef else terms["total"]
        term_vec = torch.stack([terms[k] for k in wm.heads.term_names], dim=0)
        c_next = c * (1.0 - d)
        obs = analytic_observation(s_next, a, xi, self.q0)
        o = obs if u_obs is None else obs + (u_obs * 2 - 1) * self.noise_half
        hist_next = torch.cat([hist[1:], o[None]], dim=0)
        goal_next = goal_observation(g_next["jp"], g_next["jv"], g_next["root_pos"], g_next["root_quat"], g_next["obj_pos"], g_next["obj_quat"],
                                     s_next[:, 0:3], s_next[:, 3:7], s_next[:, 27:30], s_next[:, 30:34], xi[:, XI_PHYSICS_DIM:], u_goal)
        e_track = wm.heads.tracking_error_features(s_next, ReferenceFrame(*ref_next))
        return a, s_next, r, term_vec.detach().mean(-1), d, c_next, hist_next, goal_next, e_track

    def __call__(self, s, a_prev, hist, goal, c, xi, ref_t: tuple, u_obs, g_next, ref_next: tuple, u_goal):
        return self._fn(s, a_prev, hist, goal, c, xi, ref_t, u_obs, g_next, ref_next, u_goal)
