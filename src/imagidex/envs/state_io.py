# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Read the full simulator state (qpos | qvel) as one 66-d tensor, positions relative to the env origin."""

from __future__ import annotations

import torch

from imagidex.world_model.state_spec import NQ, NV


class StateIO:
    def __init__(self, env):
        self.sim = env.sim
        self.origins = env.scene.env_origins.clone()
        assert self.sim.data.qpos.shape[-1] == NQ and self.sim.data.qvel.shape[-1] == NV, (self.sim.data.qpos.shape, self.sim.data.qvel.shape)
        robot, obj = env.scene["robot"], env.scene["object"]
        order = torch.cat([robot.indexing.free_joint_q_adr, robot.indexing.joint_q_adr, obj.indexing.free_joint_q_adr])
        assert (order == torch.arange(NQ, device=order.device)).all(), f"unexpected qpos layout: {order.tolist()}"

    def read(self) -> torch.Tensor:
        """(N, 66) copy of [qpos | qvel]."""
        # Index with [:] to get plain tensors out of mjlab's TorchArray proxies.
        s = torch.cat([self.sim.data.qpos[:], self.sim.data.qvel[:]], dim=-1).clone()
        s[:, 0:3] -= self.origins
        s[:, 27:30] -= self.origins
        return s
