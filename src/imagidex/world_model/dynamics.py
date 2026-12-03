# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Dynamics MLP f_omega (paper Table A.4: MLP (2048, 2048, 2048))."""

from __future__ import annotations

import torch
import torch.nn as nn

from imagidex.world_model.state_spec import ACT_DIM, DELTA_DIM, FEAT_DIM, XI_DIM


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...], out_dim: int, act=nn.SiLU, zero_last: bool = False, last_gain: float | None = None):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), act()]
            d = h
        last = nn.Linear(d, out_dim)
        if zero_last:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        elif last_gain is not None:
            nn.init.orthogonal_(last.weight, gain=last_gain)
            nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DynamicsMLP(nn.Module):
    """delta = f(canonical(s), a, xi_norm). Zero-initialised last layer: constant-velocity dynamics at init."""

    def __init__(self, hidden=(2048, 2048, 2048), extra_in: int = 0):
        super().__init__()
        self.mlp = MLP(FEAT_DIM + ACT_DIM + XI_DIM + extra_in, tuple(hidden), DELTA_DIM, zero_last=True)

    def forward(self, feat: torch.Tensor, action: torch.Tensor, xi_norm: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        parts = [feat, action, xi_norm] if extra is None else [feat, action, xi_norm, extra]
        return self.mlp(torch.cat(parts, dim=-1))
