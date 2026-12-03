# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Policy (goal encoder + shared decoder) and critic (paper Table A.4)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from imagidex.world_model.dynamics import MLP
from imagidex.world_model.heads import GOAL_FRAME_DIM, OBS_DIM, OBS_TERMS
from imagidex.world_model.state_spec import ACT_DIM, DESCRIPTOR_DIM, FEAT_DIM, XI_DIM

LATENT_DIM = 32
TRACK_ERROR_DIM = 6


@dataclass
class PolicyCfg:
    encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    latent_dim: int = LATENT_DIM
    history: int = 10
    future_frames: int = 10
    # Fixed per-term observation scales (divide), in OBS_TERMS order.
    obs_term_scale: tuple[float, ...] = (1.0, 5.0, 0.5, 2.0, 1.0, 0.1, 1.0, 1.0)
    # Fixed goal scales per frame: joint pos 20, joint vel 20, root pos 3, root ori 6, object pos 3, object ori 6.
    goal_term_scale: tuple[float, ...] = (1.0, 5.0, 0.05, 1.0, 0.05, 1.0)
    decoder_last_gain: float = 0.01
    # Low-pass action head: a_t = ema * a_{t-1} + (1 - ema) * dec(...). a_{t-1} is the newest entry of the observed
    # "actions" history term (noise-free in every condition), so the filter needs no state outside the observation,
    # the world model and the environment are unchanged, and BPTT differentiates through it. 0 = the original policy.
    action_ema: float = 0.0


@dataclass
class CriticCfg:
    hidden: tuple[int, ...] = (256, 128)


def _obs_scale_vector(cfg: PolicyCfg) -> torch.Tensor:
    # Term-major, matching the flattened history.
    return torch.cat([torch.full((cfg.history * d,), 1.0 / s) for (_, d), s in zip(OBS_TERMS, cfg.obs_term_scale, strict=True)])


def _goal_scale_vector(cfg: PolicyCfg) -> torch.Tensor:
    frame = torch.cat([torch.full((n,), 1.0 / s) for n, s in zip((20, 20, 3, 6, 3, 6), cfg.goal_term_scale, strict=True)])
    return torch.cat([frame.repeat(cfg.future_frames), torch.ones(DESCRIPTOR_DIM)])


class Policy(nn.Module):
    """a = dec(enc(goal), obs history)."""

    def __init__(self, cfg: PolicyCfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = MLP(cfg.future_frames * GOAL_FRAME_DIM + DESCRIPTOR_DIM, cfg.encoder_hidden, cfg.latent_dim)
        self.decoder = MLP(cfg.latent_dim + cfg.history * OBS_DIM, cfg.decoder_hidden, ACT_DIM, last_gain=cfg.decoder_last_gain)
        self.register_buffer("goal_scale", _goal_scale_vector(cfg))
        self.register_buffer("obs_scale", _obs_scale_vector(cfg))

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.encoder(goal * self.goal_scale))
        a = self.decoder(torch.cat([z, obs_hist * self.obs_scale], dim=-1))
        if self.cfg.action_ema > 0:
            # "actions" is the last term of the term-major history, oldest to newest, so its newest entry ends the row.
            a = self.cfg.action_ema * obs_hist[..., -ACT_DIM:] + (1.0 - self.cfg.action_ema) * a
        return a


class Critic(nn.Module):
    """V(canonical state, goal, xi, tracking errors) -> scalar."""

    def __init__(self, cfg: CriticCfg, pcfg: PolicyCfg):
        super().__init__()
        self.mlp = MLP(FEAT_DIM + pcfg.future_frames * GOAL_FRAME_DIM + DESCRIPTOR_DIM + XI_DIM + TRACK_ERROR_DIM, cfg.hidden, 1)
        self.register_buffer("goal_scale", _goal_scale_vector(pcfg))

    def forward(self, feat: torch.Tensor, goal: torch.Tensor, xi_norm: torch.Tensor, e_track: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([feat, goal * self.goal_scale, xi_norm, e_track], dim=-1)).squeeze(-1)
