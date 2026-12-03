# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""World model: learned dynamics + learned termination head + analytic observation and reward heads."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from imagidex.envs.rewards import TERMINATION_THRESHOLDS, termination_features  # noqa: F401  (thresholds re-exported)
from imagidex.world_model.dynamics import MLP, DynamicsMLP
from imagidex.world_model.heads import AnalyticHeads
from imagidex.world_model.state_spec import XI_PHYSICS_DIM, StateSpec, StateSpecCfg


@dataclass
class WorldModelCfg:
    hidden: tuple[int, ...] = (2048, 2048, 2048)
    term_hidden: tuple[int, ...] = (64, 64)
    state_spec: StateSpecCfg = field(default_factory=StateSpecCfg)
    term_loss_weight: float = 1.0
    # Ablations (defaults reproduce the original model). ensemble > 1: that many dynamics MLPs, each fitted on its own
    # autoregressive rollout; imagination steps with their mean delta and subtracts disagree_coef * (member std of the
    # delta, mean over its 64 normalised dims) from the reward. obj_embed > 0: a learned per-object embedding of that
    # size is appended to the dynamics input (the object is identified by its descriptor in xi).
    ensemble: int = 1
    disagree_coef: float = 0.0
    obj_embed: int = 0


class TerminationHead(nn.Module):
    """P(terminal | state, reference), from the analytic termination features."""

    def __init__(self, hidden=(64, 64)):
        super().__init__()
        self.mlp = MLP(3, tuple(hidden), 1)
        self.register_buffer("scale", 1.0 / torch.tensor(TERMINATION_THRESHOLDS))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.mlp(feats * self.scale).squeeze(-1)


class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelCfg, heads: AnalyticHeads, device, descriptors: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        self.spec = StateSpec(cfg.state_spec, device)
        self.dynamics = DynamicsMLP(hidden=cfg.hidden, extra_in=cfg.obj_embed)
        # Members 1.. of an ensemble; member 0 keeps the name `dynamics` so single-model checkpoints still load.
        self.extra = nn.ModuleList(DynamicsMLP(hidden=cfg.hidden, extra_in=cfg.obj_embed) for _ in range(cfg.ensemble - 1))
        if cfg.obj_embed:
            assert descriptors is not None, "obj_embed needs the object descriptors"
            self.register_buffer("desc_table", descriptors.float().clone())
            self.obj_emb = nn.Embedding(descriptors.shape[0], cfg.obj_embed)
            nn.init.normal_(self.obj_emb.weight, std=0.1)
        self.term_head = TerminationHead(cfg.term_hidden)
        self.heads = heads  # no parameters
        self.to(device)

    def members(self) -> list[nn.Module]:
        return [self.dynamics, *self.extra]

    def _extra_input(self, xi: torch.Tensor) -> torch.Tensor | None:
        if not self.cfg.obj_embed:
            return None
        desc = xi[..., XI_PHYSICS_DIM:]
        ident = ((desc[..., None, :] - self.desc_table) ** 2).sum(-1).argmin(-1)
        return self.obj_emb(ident)

    def _deltas(self, s, action, xi, members) -> torch.Tensor:
        feat, xn, extra = self.spec.canonical(s), self.spec.normalize_xi(xi), self._extra_input(xi)
        return torch.stack([m(feat, action, xn, extra) for m in members])

    def step(self, s: torch.Tensor, action: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """s_{t+1} = integrate(s_t, f(s_t, a_t, xi)); an ensemble integrates its mean delta."""
        return self.step_dis(s, action, xi)[0]

    def step_dis(self, s: torch.Tensor, action: torch.Tensor, xi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(s_{t+1}, disagreement): member std of the normalised delta, mean over its dims (0 for one model)."""
        d = self._deltas(s, action, xi, self.members())
        dis = d.std(0).mean(-1) if d.shape[0] > 1 else torch.zeros(s.shape[:-1], device=s.device)
        return self.spec.integrate(s, d.mean(0)), dis

    def _loss_step(self, s, a, xi, s_true, done, ref_root_pos, ref_obj_pos, ref_obj_quat, member=None):
        """One autoregressive step of Eq. 1: returns (s_next, sq_err (n, 64), term_bce (n,), logits (n,))."""
        s_next = self.step(s, a, xi) if member is None else self.spec.integrate(s, self._deltas(s, a, xi, [member])[0])
        e = self.spec.error_vector(s_next, s_true)
        feats = termination_features(s_next[..., 0:3], s_next[..., 27:30], s_next[..., 30:34], ref_root_pos, ref_obj_pos, ref_obj_quat)
        logits = self.term_head(feats)
        bce = F.binary_cross_entropy_with_logits(logits, done, reduction="none")
        return s_next, e * e, bce, logits

    def enable_compile(self, mode: str | None = "default") -> None:
        """Compile the whole k-step window loss as one function; "reduce-overhead" replays it as CUDA graphs."""
        self._cudagraphs = mode == "reduce-overhead"
        self._window_loss_fn = torch.compile(self._window_loss, mode=None if mode == "default" else mode, dynamic=False) if mode else self._window_loss

    def window_loss(self, states, a_exec, xi, done, ref_root_pos, ref_obj_pos, ref_obj_quat):
        """k-step autoregressive loss. states (k+1, n, 66), a_exec (k, n, 26), xi (n, X), done (k, n); references (k, n, ·)
        of the target frame of each transition, for the termination features of state j + 1."""
        fn = getattr(self, "_window_loss_fn", None) or self._window_loss
        if getattr(self, "_cudagraphs", False):
            torch.compiler.cudagraph_mark_step_begin()
        loss, state_loss, term_bce, nse_1, nse_k, term_acc = fn(states, a_exec, xi, done, ref_root_pos, ref_obj_pos, ref_obj_quat)
        metrics = dict(state_loss=state_loss, term_bce=term_bce, nse_1step=nse_1, nse_kstep=nse_k, term_acc=term_acc)
        return loss, {k: v.detach().clone() for k, v in metrics.items()}

    def _window_loss(self, states, a_exec, xi, done, ref_root_pos, ref_obj_pos, ref_obj_quat):
        """Each ensemble member rolls the window out on its own predictions; losses are summed over members, metrics
        are those of member 0."""
        k = a_exec.shape[0]
        total_state, total_term, acc = 0.0, 0.0, 0.0
        err_first, err_last = None, None
        members = self.members()
        for mi, member in enumerate(members):
            s = states[0]
            for j in range(k):
                s, sq, bce, logits = self._loss_step(s, a_exec[j], xi, states[j + 1], done[j], ref_root_pos[j], ref_obj_pos[j], ref_obj_quat[j],
                                                     member=member if len(members) > 1 else None)
                total_state = total_state + sq.sum(-1).mean()
                total_term = total_term + bce.mean()
                if mi == 0:
                    with torch.no_grad():
                        nse = sq.mean(-1).mean()
                        err_first = nse if j == 0 else err_first
                        err_last = nse
                        acc = acc + ((logits > 0).float() == done[j]).float().mean()
        total_state, total_term = total_state / len(members), total_term / len(members)
        loss = total_state / k + self.cfg.term_loss_weight * total_term / k
        return loss, (total_state / k).detach(), (total_term / k).detach(), err_first.detach(), err_last.detach(), (acc / k).detach()

    @torch.no_grad()
    def rollout_error(self, states: torch.Tensor, a_exec: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """Open-loop k-step normalised squared error per step (k,), averaged over the batch."""
        s = states[0]
        out = []
        for j in range(a_exec.shape[0]):
            s = self.step(s, a_exec[j], xi)
            out.append(self.spec.normalized_sq_error(s, states[j + 1]).mean())
        return torch.stack(out)
