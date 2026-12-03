# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Imagined rollouts through the world model (paper §3.3)."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from imagidex.data.replay_buffer import StartBatch
from imagidex.envs.library import MotionLibrary
from imagidex.imagination.compiled import ImagRolloutStep
from imagidex.policy.nets import Policy
from imagidex.world_model.heads import OBS_NOISE_HALF, ReferenceFrame, analytic_observation, goal_observation
from imagidex.world_model.state_spec import XI_PHYSICS_DIM
from imagidex.world_model.world_model import WorldModel


@dataclass
class ImagRollout:
    states: torch.Tensor  # (H+1, n, 66)
    actions: torch.Tensor  # (H, n, 26)
    rewards: torch.Tensor  # (H, n) r_{t+1}
    dhat: torch.Tensor  # (H+1, n) predicted termination probability of s_t (d_0 = 0)
    survival: torch.Tensor  # (H+1, n) c_t
    goals: torch.Tensor  # (H+1, n, goal dim)
    e_track: torch.Tensor  # (H+1, n, 6)
    reward_terms: dict  # mean of each reward term over the rollout (diagnostics)


def _slice_ref(ref: ReferenceFrame, t: int, n: int) -> tuple:
    sl = slice(t * n, (t + 1) * n)
    return tuple(getattr(ref, f.name)[sl] for f in fields(ReferenceFrame))


def imagine(wm: WorldModel, policy: Policy, lib: MotionLibrary, start: StartBatch, horizon: int, future_frames: int,
            obs_noise: bool, step_fn: ImagRolloutStep) -> ImagRollout:
    device = start.state.device
    n = start.state.shape[0]
    q0 = lib.default_joint_pos
    step_fn.begin_rollout()
    noise_half = OBS_NOISE_HALF.to(device)

    def add_noise(o):
        return o + (torch.rand_like(o) * 2 - 1) * noise_half if obs_noise else o

    hist = torch.stack([add_noise(analytic_observation(start.hist_states[i], start.hist_actions[i], start.xi, q0)) for i in range(start.hist_states.shape[0])])
    s, a_prev = start.state, start.prev_action
    c = torch.ones(n, device=device)

    # All target frames of the rollout are known up front, so gather references and goal windows in one batched call.
    frames = torch.minimum(start.frame[None, :] + torch.arange(horizon + 1, device=device)[:, None], lib.last_frame_of(start.frame)[None, :])
    ref_all = lib.reference_frame(frames.reshape(-1))
    win_all = lib.goal_window(frames.reshape(-1), future_frames)

    def win_at(t: int) -> dict[str, torch.Tensor]:
        return {k: v[t * n : (t + 1) * n] for k, v in win_all.items()}

    u0 = torch.rand(n, future_frames, 18, device=device) if obs_noise else None
    w0 = win_at(0)
    goals = [goal_observation(w0["jp"], w0["jv"], w0["root_pos"], w0["root_quat"], w0["obj_pos"], w0["obj_quat"], s[:, 0:3], s[:, 3:7], s[:, 27:30], s[:, 30:34], start.xi[:, XI_PHYSICS_DIM:], u0)]
    e_tracks = [wm.heads.tracking_error_features(s, ReferenceFrame(*_slice_ref(ref_all, 0, n)))]
    states, actions, rewards = [s], [], []
    dhats, survivals = [torch.zeros(n, device=device)], [c]
    term_sum = torch.zeros(len(wm.heads.term_names), device=device)

    for t in range(horizon):
        u_obs = torch.rand(n, hist.shape[-1], device=device) if obs_noise else None
        u_goal = torch.rand(n, future_frames, 18, device=device) if obs_noise else None
        a, s, r, term_mean, d, c, hist, goal, e_track = step_fn(s, a_prev, hist, goals[-1], c, start.xi, _slice_ref(ref_all, t, n), u_obs, win_at(t + 1), _slice_ref(ref_all, t + 1, n), u_goal)
        term_sum += term_mean
        a_prev = a
        states.append(s)
        actions.append(a)
        rewards.append(r)
        dhats.append(d)
        survivals.append(c)
        goals.append(goal)
        e_tracks.append(e_track)

    return ImagRollout(torch.stack(states), torch.stack(actions), torch.stack(rewards), torch.stack(dhats), torch.stack(survivals),
                       torch.stack(goals), torch.stack(e_tracks), {k: float(v / horizon) for k, v in zip(wm.heads.term_names, term_sum.tolist())})
