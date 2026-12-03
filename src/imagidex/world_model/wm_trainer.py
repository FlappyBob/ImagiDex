# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""World-model fitting on k-step replay windows (paper Eq. 1, Table A.5)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from imagidex.data.replay_buffer import ReplayBuffer, WindowBatch
from imagidex.envs.library import MotionLibrary
from imagidex.world_model.world_model import WorldModel


@dataclass
class WMTrainerCfg:
    window: int = 8
    batches_per_update: int = 10
    batch_size: int = 2048
    lr: float = 2e-4
    grad_clip: float = 1.0
    compile: str | None = "reduce-overhead"  # whole k-step window loss, replayed as CUDA graphs


class WorldModelTrainer:
    def __init__(self, wm: WorldModel, lib: MotionLibrary, cfg: WMTrainerCfg):
        self.wm, self.lib, self.cfg = wm, lib, cfg
        # fused: one kernel per step, with `step` kept on the GPU.
        self.opt = torch.optim.Adam(wm.parameters(), lr=cfg.lr, fused=True)
        wm.enable_compile(cfg.compile)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def loss_on(self, w: WindowBatch):
        lib = self.lib
        return self.wm.window_loss(w.states, w.a_exec, w.xi, w.done, lib.root_pos[w.frame], lib.obj_pos[w.frame], lib.obj_quat[w.frame])

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        mask = buffer.window_mask(self.cfg.window)
        return self.update_on([buffer.sample_windows(self.cfg.batch_size, self.cfg.window, mask) for _ in range(self.cfg.batches_per_update)])

    def update_on(self, batches: list[WindowBatch]) -> dict[str, float]:
        agg: dict[str, torch.Tensor] = {}
        for w in batches:
            loss, m = self.loss_on(w)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
            self.opt.step()
            m["loss"] = loss.detach()
            m["grad_norm"] = gn.detach()
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
        return {k: float(v) / len(batches) for k, v in agg.items()}

    @torch.no_grad()
    def online_error(self, buffer: ReplayBuffer, n: int = 1024, k: int = 8) -> torch.Tensor:
        """k-step open-loop error on replay windows, (k,)."""
        w = buffer.sample_windows(n, k)
        return self.wm.rollout_error(w.states, w.a_exec, w.xi)
