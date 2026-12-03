# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Per-environment context xi: object friction 1, encoder bias 20, object COM offset 3, object mass ratio 1, object descriptor."""

from __future__ import annotations

import torch

from imagidex.world_model.state_spec import XI_DIM


class SimContext:
    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        obj = env.scene["object"]
        self.geom = int(obj.indexing.geom_ids[0].item())
        self.body = int(obj.indexing.body_ids[0].item())
        n, model = env.num_envs, env.sim.model
        # Each world may hold a different object, so nominal mass and COM are per world, read before randomization.
        self.com_nominal = self._per_world(model.body_ipos, 3).clone()
        self.mass_nominal = self._per_world(model.body_mass, 1).clone()
        assert self.com_nominal.shape == (n, 3)

    def _per_world(self, field: torch.Tensor, width: int) -> torch.Tensor:
        """This body's value of a model field that may or may not be expanded per world, as (N, width)."""
        per_body = field[..., self.body, :] if width > 1 else field[..., self.body]
        return per_body.reshape(-1, width).expand(self.env.num_envs, width)

    def read(self) -> torch.Tensor:
        model = self.env.sim.model
        n = self.env.num_envs
        fr = model.geom_friction
        friction = fr[:, self.geom, 0] if fr.dim() == 3 else fr[self.geom, 0].expand(n)
        com = self._per_world(model.body_ipos, 3) - self.com_nominal
        ratio = self._per_world(model.body_mass, 1) / self.mass_nominal
        descriptor = self.env.command_manager.get_term("reference").world_descriptor
        xi = torch.cat([friction.reshape(n, 1), self.robot.data.encoder_bias, com, ratio, descriptor], dim=-1)
        assert xi.shape == (n, XI_DIM)
        return xi.clone()
