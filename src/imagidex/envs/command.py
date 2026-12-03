# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Reference command with return-based reset sampling.

Holds the target frame of each env, resets the hand and object onto the reference, and keeps the per-bin return
estimates of SuperMimic-Rep's sampler. Also the one place that reads the simulator state for observations, rewards and
terminations, so all of them see the same qpos and qvel the replay buffer records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

from imagidex.envs.library import MotionLibrary
from imagidex.envs.sampler_math import normalized_returns_to_go
from imagidex.envs.state_io import StateIO
from imagidex.world_model.heads import AnalyticHeads, ReferenceFrame

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class GraspCommand(CommandTerm):
    cfg: GraspCommandCfg
    _env: ManagerBasedRlEnv

    def __init__(self, cfg: GraspCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.robot_name]
        self.object = env.scene[cfg.object_name]
        self.library: MotionLibrary
        self.heads: AnalyticHeads
        self.library, self.heads, descriptors = cfg.assets_fn(self.device, self.robot.data.soft_joint_pos_limits[0].clone())
        print(f"[INFO] {self.library.summary()}")
        # A world keeps its object for life, so it only ever samples that object's clips.
        self.world_object = torch.as_tensor(cfg.world_object_fn(env.num_envs), dtype=torch.long, device=self.device)
        self.world_descriptor = descriptors[self.world_object]
        self.state_io = StateIO(env)
        lib = self.library

        n = self.num_envs
        self.frame = torch.zeros(n, dtype=torch.long, device=self.device)
        self.clip_end = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.bin_return = torch.full((lib.num_bins,), 1.0, device=self.device)
        self.bin_memory = torch.full((lib.num_bins,), 1.0 / lib.num_bins, device=self.device)
        self.time_limit_steps = int(math.ceil(env.cfg.episode_length_s / env.step_dt))
        self.max_ep_steps = self.time_limit_steps + 2
        self.forced_frame = torch.full((n,), -1, dtype=torch.long, device=self.device)  # evaluation hook
        self.ep_rewards = torch.zeros(n, self.max_ep_steps, device=self.device)
        self.ep_bins = torch.zeros(n, self.max_ep_steps, dtype=torch.long, device=self.device)
        self.ep_len = torch.zeros(n, dtype=torch.long, device=self.device)
        self._gamma_pow = cfg.gamma ** torch.arange(self.max_ep_steps, device=self.device, dtype=torch.float64)
        # Goal-window bonuses can exceed this near a clip end; those returns clip at 1.
        self.g_max = cfg.g_max if cfg.g_max is not None else self.heads.reward_cfg.max_step_reward / (1.0 - cfg.gamma)
        for k in ("error_object_pos", "error_root_pos", "error_joint_pos", "sampling_entropy"):
            self.metrics[k] = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ what the other managers read

    def state(self) -> torch.Tensor:
        return self.state_io.read()

    @property
    def reference(self) -> ReferenceFrame:
        return self.library.reference_frame(self.frame)

    @property
    def command(self) -> torch.Tensor:
        return self.library.joint_pos[self.frame]

    def _update_metrics(self):
        s, r = self.state(), self.library.ref(self.frame)
        self.metrics["error_object_pos"] = torch.norm(s[:, 27:30] - r.obj_pos, dim=-1)
        self.metrics["error_root_pos"] = torch.norm(s[:, 0:3] - r.root_pos, dim=-1)
        self.metrics["error_joint_pos"] = torch.norm(s[:, 7:27] - r.joint_pos, dim=-1)

    # ------------------------------------------------------------------ reward bookkeeping for the sampler

    def _log_step_rewards(self, env_mask: torch.Tensor | None = None) -> None:
        reward = getattr(self._env, "reward_buf", None)
        if reward is None:
            return
        ids = torch.arange(self.num_envs, device=self.device) if env_mask is None else env_mask.nonzero().squeeze(-1)
        if ids.numel() == 0:
            return
        pos = self.ep_len[ids].clamp_max(self.max_ep_steps - 1)
        self.ep_rewards[ids, pos] = reward[ids]
        self.ep_bins[ids, pos] = self.library.bin_of_frame(self.frame[ids])
        self.ep_len[ids] = torch.minimum(self.ep_len[ids] + 1, torch.full_like(pos, self.max_ep_steps))

    def _finalize_episodes(self, env_ids: torch.Tensor) -> None:
        """Fold the finished episodes' discounted returns-to-go into the per-bin estimates."""
        cfg = self.cfg
        lens = self.ep_len[env_ids]
        if lens.sum() == 0:
            return
        T = int(lens.max().item())
        r = self.ep_rewards[env_ids, :T].double()
        bins = self.ep_bins[env_ids, :T]
        tmask = torch.arange(T, device=self.device)[None, :] < lens[:, None]
        r = r * tmask
        gp = self._gamma_pow[:T]
        rtg = torch.flip(torch.cumsum(torch.flip(r * gp[None, :], [1]), 1), [1]) / gp[None, :]
        terminated = self._env.termination_manager.terminated[env_ids]
        # A clip longer than the time limit truncates the episode: its last steps have no return-to-go worth trusting.
        truncated = ~terminated & ~self.clip_end[env_ids]
        remaining = lens[:, None] - torch.arange(T, device=self.device)[None, :]
        tmask = tmask & ~(truncated[:, None] & (remaining < cfg.min_remaining_steps))
        rem_term = self.library.last_frame_of(self.frame[env_ids]) - self.frame[env_ids]
        n_star = torch.where(terminated, torch.minimum(lens + rem_term, torch.full_like(lens, self.time_limit_steps)), lens)
        g_norm = normalized_returns_to_go(rtg, n_star, cfg.gamma, self.g_max)
        valid = tmask.reshape(-1)
        b = bins.reshape(-1)[valid]
        g = g_norm.reshape(-1)[valid].float()
        if b.numel() == 0:
            return
        sums = torch.zeros(self.library.num_bins, device=self.device).index_add_(0, b, g)
        cnts = torch.zeros(self.library.num_bins, device=self.device).index_add_(0, b, torch.ones_like(g))
        touched = cnts > 0
        self.bin_return[touched] = (1 - cfg.ema_alpha) * self.bin_return[touched] + cfg.ema_alpha * (sums[touched] / cnts[touched])
        self.ep_len[env_ids] = 0

    def _sample_frames(self, env_ids: torch.Tensor) -> torch.Tensor:
        """A start frame for each env, from clips of the object that env simulates."""
        lib = self.library
        out = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
        objects = self.world_object[env_ids]
        for obj in objects.unique():
            slots = (objects == obj).nonzero().squeeze(-1)
            bins = (lib.bin_object == obj).nonzero().squeeze(-1)
            out[slots] = self._sample_from_bins(bins, len(slots))
        return out

    def _sample_from_bins(self, bins: torch.Tensor, n: int) -> torch.Tensor:
        lib, cfg = self.library, self.cfg
        if cfg.sampling_mode == "start":
            chosen = bins[torch.randint(0, len(bins), (n,), device=self.device)]
            return lib.clip_start[lib.frame_clip[lib.bin_start[chosen]]]
        if cfg.sampling_mode == "uniform":
            p = (lib.bin_end[bins] - lib.bin_start[bins]).float()
        else:
            hard = torch.softmax(-cfg.softmax_temp * self.bin_return[bins], dim=0)
            self.bin_memory[bins] = (1 - cfg.memory_alpha) * self.bin_memory[bins] + cfg.memory_alpha * hard
            memory = self.bin_memory[bins] / self.bin_memory[bins].sum()
            p = cfg.uniform_ratio / len(bins) + cfg.hard_ratio * hard + cfg.memory_ratio * memory
            self.metrics["sampling_entropy"][:] = -(p / p.sum() * (p / p.sum() + 1e-12).log()).sum() / math.log(max(len(bins), 2))
        b = bins[torch.multinomial(p / p.sum(), n, replacement=True)]
        f = lib.bin_start[b] + (torch.rand(n, device=self.device) * (lib.bin_end[b] - lib.bin_start[b]).float()).long()
        return torch.minimum(f, lib.last_frame_of(f) - 2).clamp_min(lib.clip_start[lib.frame_clip[f]])

    # ------------------------------------------------------------------ resets

    def _write_reference(self, env_ids: torch.Tensor, frame: torch.Tensor, noisy: bool) -> None:
        r = self.library.ref(frame)
        origins = self._env.scene.env_origins[env_ids]
        n = len(env_ids)
        root_pos, root_quat, joint_pos = r.root_pos + origins, r.root_quat.clone(), r.joint_pos.clone()
        root_vel, joint_vel = torch.cat([r.root_lin_vel, r.root_ang_vel], dim=-1), r.joint_vel
        obj_pos, obj_quat = r.obj_pos + origins, r.obj_quat
        if noisy:
            c = self.cfg
            root_pos = root_pos + sample_uniform(-c.noise_root_pos, c.noise_root_pos, (n, 3), device=self.device)
            euler = sample_uniform(-c.noise_root_rot, c.noise_root_rot, (n, 3), device=self.device)
            root_quat = quat_mul(quat_from_euler_xyz(euler[:, 0], euler[:, 1], euler[:, 2]), root_quat)
            joint_pos = joint_pos + sample_uniform(-c.noise_joint_pos, c.noise_joint_pos, joint_pos.shape, device=self.device)
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        self.robot.write_joint_state_to_sim(torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1]), joint_vel, env_ids=env_ids)
        self.robot.write_root_state_to_sim(torch.cat([root_pos, root_quat, root_vel], dim=-1), env_ids=env_ids)
        obj_vel = torch.cat([r.obj_lin_vel, r.obj_ang_vel], dim=-1)
        self.object.write_root_state_to_sim(torch.cat([obj_pos, obj_quat, obj_vel], dim=-1), env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)
        self.object.reset(env_ids=env_ids)

    def _resample_command(self, env_ids: torch.Tensor):
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[env_ids] = True
        if hasattr(self._env, "reward_buf"):
            self._log_step_rewards(mask)
            self._finalize_episodes(env_ids)
        self.ep_len[env_ids] = 0
        sampled = self._sample_frames(env_ids)
        forced = self.forced_frame[env_ids]
        self.frame[env_ids] = torch.where(forced >= 0, forced, sampled)
        self.clip_end[env_ids] = False
        self._write_reference(env_ids, self.frame[env_ids], noisy=self.cfg.reset_noise)

    def _update_command(self, env_ids: torch.Tensor | None = None):
        last = self.library.last_frame_of(self.frame)
        if env_ids is None:
            reset_buf = getattr(self._env, "reset_buf", None)
            self._log_step_rewards(None if reset_buf is None else ~reset_buf)
            self.frame += 1
        else:
            self.frame[env_ids] += 1
        over = self.frame > last
        if over.any():
            self.clip_end |= over
            self.frame = torch.where(over, last, self.frame)


@dataclass(kw_only=True)
class GraspCommandCfg(CommandTermCfg):
    assets_fn: object  # (device, joint limits) -> (MotionLibrary, AnalyticHeads, object descriptors (O, D))
    world_object_fn: object  # num_envs -> object index per world
    robot_name: str = "robot"
    object_name: str = "object"
    future_frames: int = 10
    sampling_mode: Literal["return", "uniform", "start"] = "return"
    reset_noise: bool = True
    noise_root_pos: float = 0.003
    noise_root_rot: float = 0.02
    noise_joint_pos: float = 0.02
    uniform_ratio: float = 0.5
    hard_ratio: float = 0.4
    memory_ratio: float = 0.1
    softmax_temp: float = 25.0
    g_max: float | None = None  # largest attainable discounted return; None: the reward's max step reward / (1 - gamma)
    gamma: float = 0.99
    ema_alpha: float = 0.05
    memory_alpha: float = 0.01
    min_remaining_steps: int = 100
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: ManagerBasedRlEnv) -> GraspCommand:
        return GraspCommand(self, env)
