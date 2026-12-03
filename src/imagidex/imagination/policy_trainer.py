# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Short-horizon actor-critic through the frozen world model (paper §3.3, Table A.5)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from imagidex.data.replay_buffer import ReplayBuffer, StartBatch
from imagidex.envs.library import MotionLibrary
from imagidex.imagination.compiled import ImagRolloutStep
from imagidex.imagination.rollout import ImagRollout, imagine
from imagidex.policy.nets import Critic, Policy
from imagidex.world_model.heads import OBS_NOISE_HALF, analytic_observation, flatten_history_term_major
from imagidex.world_model.state_spec import ACT_DIM
from imagidex.world_model.world_model import WorldModel


@dataclass
class PolicyTrainerCfg:
    horizon: int = 32
    batch_size: int = 4096
    history: int = 10
    future_frames: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0
    grad_clip_value: float = 0.1
    critic_lr: float = 2e-4
    critic_grad_clip: float = 1.0
    critic_epochs: int = 5
    critic_minibatches: int = 4
    obs_noise: bool = True
    compile: str | None = "reduce-overhead"
    # Observation-Lipschitz penalty (CAPS-style spatial smoothness): lipschitz_coef * E || pi(o + delta, g) - pi(o, g) ||^2
    # on the start observations, delta uniform within lipschitz_scale times the sensor-noise half-widths (actions term:
    # lipschitz_action_half). It bounds the policy's feedback gain directly, without relying on the world model to
    # predict the cost of shaking. 0 = off.
    lipschitz_coef: float = 0.0
    lipschitz_scale: float = 1.0
    lipschitz_action_half: float = 0.05


def policy_objective(ro: ImagRollout, terminal_values: torch.Tensor, gamma: float) -> torch.Tensor:
    """J = mean_n [ sum_t gamma^t c_t r_{t+1} + gamma^H c_H V_H ], Eq. 2. V_H keeps the gradient with respect to s_H."""
    H = ro.rewards.shape[0]
    disc = gamma ** torch.arange(H, device=ro.rewards.device, dtype=ro.rewards.dtype)
    return ((disc[:, None] * ro.survival[:-1] * ro.rewards).sum(0) + (gamma**H) * ro.survival[-1] * terminal_values).mean()


@torch.no_grad()
def gae_targets(rewards: torch.Tensor, dhat_next: torch.Tensor, values: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """R_t = r_{t+1} + gamma (1 - d_{t+1}) [ (1-lam) V_{t+1} + lam R_{t+1} ], R_H = V_H, Eq. 3."""
    H = rewards.shape[0]
    R = values[H].clone()
    out = torch.empty_like(rewards)
    for t in range(H - 1, -1, -1):
        R = rewards[t] + gamma * (1.0 - dhat_next[t]) * ((1.0 - lam) * values[t + 1] + lam * R)
        out[t] = R
    return out


def fused_step(opt: torch.optim.Optimizer, skip: torch.Tensor) -> None:
    """``opt.step()`` that is a no-op where ``skip`` (0-dim float32 GPU tensor) is 1. No host sync."""
    opt.found_inf = skip
    try:
        opt.step()
    finally:
        del opt.found_inf


def clip_and_step(opt: torch.optim.Optimizer, params, max_norm: float, clip_value: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip global then elementwise, and step unless the gradient norm is non-finite."""
    params = [p for p in params if p.grad is not None]
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
    torch.nn.utils.clip_grad_value_(params, clip_value)
    skipped = (~torch.isfinite(gn)).float()
    fused_step(opt, skipped)
    return gn, skipped


class PolicyTrainer:
    def __init__(self, wm: WorldModel, policy: Policy, critic: Critic, lib: MotionLibrary, cfg: PolicyTrainerCfg):
        self.wm, self.policy, self.critic, self.lib, self.cfg = wm, policy, critic, lib, cfg
        self.opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, betas=cfg.betas, fused=True)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr, fused=True)
        self.step_fn = ImagRolloutStep(wm, policy, lib.default_joint_pos, compile_mode=cfg.compile)

    def set_lr(self, lr: float) -> None:
        for g in (*self.opt.param_groups, *self.critic_opt.param_groups):
            g["lr"] = lr

    def lipschitz_penalty(self, start: StartBatch, goal: torch.Tensor) -> torch.Tensor:
        """E || pi(o + delta, g) - pi(o, g) ||^2 (sum over action dims) on the noise-free start observation history."""
        cfg = self.cfg
        q0 = self.lib.default_joint_pos
        hist = torch.stack([analytic_observation(start.hist_states[i], start.hist_actions[i], start.xi, q0) for i in range(start.hist_states.shape[0])])
        obs = flatten_history_term_major(hist)
        if not hasattr(self, "_lip_half"):
            half = OBS_NOISE_HALF.to(obs.device).clone()
            half[-ACT_DIM:] = cfg.lipschitz_action_half
            self._lip_half = flatten_history_term_major(half.expand(hist.shape[0], 1, -1).contiguous())[0] * cfg.lipschitz_scale
        delta = (torch.rand_like(obs) * 2 - 1) * self._lip_half
        a0 = self.policy(obs, goal)
        a1 = self.policy(obs + delta, goal)
        return (a1 - a0).pow(2).sum(-1).mean()

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        return self.update_on(buffer.sample_starts(self.cfg.batch_size, self.cfg.history))

    def update_on(self, start: StartBatch) -> dict[str, float]:
        cfg = self.cfg
        xi_norm = self.wm.spec.normalize_xi(start.xi)

        # ---- actor: BPTT through the frozen world model
        self.wm.requires_grad_(False)
        self.critic.requires_grad_(False)
        ro = imagine(self.wm, self.policy, self.lib, start, cfg.horizon, cfg.future_frames, cfg.obs_noise, self.step_fn)
        H1, n, _ = ro.states.shape
        feat = self.wm.spec.canonical(ro.states.reshape(H1 * n, -1)).reshape(H1, n, -1)
        v_H = self.critic(feat[-1], ro.goals[-1], xi_norm, ro.e_track[-1])
        J = policy_objective(ro, v_H, cfg.gamma)
        loss = -J / cfg.horizon
        lip = None
        if cfg.lipschitz_coef > 0:
            lip = self.lipschitz_penalty(start, ro.goals[0].detach())
            loss = loss + cfg.lipschitz_coef * lip
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn, skipped = clip_and_step(self.opt, self.policy.parameters(), cfg.grad_clip_norm, cfg.grad_clip_value)
        self.wm.requires_grad_(True)
        self.critic.requires_grad_(True)

        metrics = {
            "imag_objective": float(J.detach()),
            "imag_return_undisc": float((ro.survival[:-1] * ro.rewards).sum(0).mean().detach()),
            "imag_reward_mean": float(ro.rewards.mean().detach()),
            "imag_survival_H": float(ro.survival[-1].mean().detach()),
            "imag_dhat_mean": float(ro.dhat[1:].mean().detach()),
            "policy_grad_norm": float(gn),
            "skipped_nonfinite": float(skipped),
            "action_abs_mean": float(ro.actions.abs().mean().detach()),
            "action_rate_rms": float((ro.actions[1:] - ro.actions[:-1]).pow(2).mean().sqrt().detach()),
        }
        if lip is not None:
            metrics["lipschitz"] = float(lip.detach())
        metrics.update({f"imag_r/{k}": v for k, v in ro.reward_terms.items()})

        # ---- critic: fit to GAE targets of this rollout, targets fixed
        with torch.no_grad():
            feat_d, goals_d, e_d = feat.detach(), ro.goals.detach(), ro.e_track.detach()
            xi_rep = xi_norm[None].expand(H1, n, -1)
            values = self.critic(feat_d.reshape(H1 * n, -1), goals_d.reshape(H1 * n, -1), xi_rep.reshape(H1 * n, -1), e_d.reshape(H1 * n, -1)).reshape(H1, n)
            targets = gae_targets(ro.rewards.detach(), ro.dhat[1:].detach(), values, cfg.gamma, cfg.gae_lambda)
            X_feat, X_goal = feat_d[:-1].reshape(-1, feat_d.shape[-1]), goals_d[:-1].reshape(-1, goals_d.shape[-1])
            X_xi, X_e = xi_rep[:-1].reshape(-1, xi_rep.shape[-1]), e_d[:-1].reshape(-1, e_d.shape[-1])
            Y = targets.reshape(-1)
            skip = (~torch.stack([torch.isfinite(t).all() for t in (X_feat, X_goal, X_xi, X_e, Y)]).all()).float()
        metrics["critic_skipped_nonfinite"] = float(skip)
        N = Y.shape[0]
        mb = N // cfg.critic_minibatches
        last = torch.zeros((), device=Y.device)
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(N, device=Y.device)
            for i in range(cfg.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                closs = torch.nn.functional.mse_loss(self.critic(X_feat[idx], X_goal[idx], X_xi[idx], X_e[idx]), Y[idx])
                self.critic_opt.zero_grad(set_to_none=True)
                closs.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.critic_grad_clip)
                fused_step(self.critic_opt, skip)
                last = closs.detach()
        metrics["critic_loss"] = float(torch.where(skip > 0, torch.zeros_like(last), last))
        metrics["critic_value_mean"] = float(values.mean())
        metrics["critic_target_mean"] = float(targets.mean())
        return metrics
