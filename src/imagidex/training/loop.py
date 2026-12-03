# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Training loop (paper Algorithm A.1): collect -> fit world model -> improve policy."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from imagidex.envs.grasp_env import COMMAND, GraspEnvArgs, make_env
from imagidex.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from imagidex.policy.nets import Critic, CriticCfg, Policy, PolicyCfg
from imagidex.training.optim import load_optimizer_state
from imagidex.training.schedule import cosine_lr, sim_steps_this_iter
from imagidex.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from imagidex.world_model.world_model import WorldModel, WorldModelCfg


@dataclass
class ScheduleCfg:
    total_iterations: int = 40_000
    updates_per_env_step: float = 0.4  # UTD
    warmup_sim_steps: int = 40
    lr_final_ratio: float = 0.03
    lr_decay_fraction: float = 250_000 / 320_000
    log_interval: int = 50
    checkpoint_interval: int = 2000
    max_hours: float | None = None
    stop_at: int | None = None  # stop at this iteration, the learning rate still following total_iterations


@dataclass
class TrainConfig:
    run_name: str = "debug"
    log_root: Path = Path("logs")
    seed: int = 0
    device: str = "cuda:0"
    env: GraspEnvArgs | None = None
    world_model: WorldModelCfg = field(default_factory=WorldModelCfg)
    wm_trainer: WMTrainerCfg = field(default_factory=WMTrainerCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
    policy_trainer: PolicyTrainerCfg = field(default_factory=PolicyTrainerCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    resume: Path | None = None


def config_dict(cfg: TrainConfig) -> dict:
    """asdict(cfg) for config.json. The bench-only fields (GraspEnvArgs.hand_only, GraspRewardCfg.spec and termination)
    are left out while unset, so every other run writes the same config.json as before they existed."""
    d = asdict(cfg)
    env = d.get("env") or {}
    if env.get("hand_only") is False:
        del env["hand_only"]
    for k in ("spec", "termination"):
        if env.get("reward") and env["reward"].get(k) is None:
            del env["reward"][k]
    return d


class Trainer:
    def __init__(self, cfg: TrainConfig, helper: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, helper_fraction: float = 0.0,
                 policy_fn: Callable[[PolicyCfg], torch.nn.Module] | None = None):
        """``helper(policy obs, goal obs) -> action`` drives the first ``helper_fraction`` of the worlds instead of the
        policy, so the world model also fits on another policy's transitions (mixed collection). Imagination starts
        are drawn from the whole buffer, the helper's states included. ``policy_fn(cfg.policy)`` builds the trained
        policy instead of ``Policy`` (bench: a residual on a frozen base policy)."""
        self.cfg = cfg
        self.helper = helper
        torch.manual_seed(cfg.seed)
        self.device = cfg.device
        self.log_dir = Path(cfg.log_root) / cfg.run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "config.json").write_text(json.dumps(config_dict(cfg), indent=2, default=str))
        self.writer = SummaryWriter(str(self.log_dir / "tb"))

        cfg.env.seed = cfg.seed
        self.env = make_env(cfg.env, device=self.device)
        env = self.env
        self.command = env.command_manager.get_term(COMMAND)
        self.lib = self.command.library
        self.buffer = env.recorder_manager.get_term("replay").buffer
        self.helper_envs = torch.arange(env.num_envs, device=self.device) < round(helper_fraction * env.num_envs)
        self.wm = WorldModel(cfg.world_model, self.command.heads, self.device, descriptors=torch.unique(self.command.world_descriptor, dim=0))
        self.policy = (policy_fn or Policy)(cfg.policy).to(self.device)
        self.critic = Critic(cfg.critic, cfg.policy).to(self.device)
        self.wm_trainer = WorldModelTrainer(self.wm, self.lib, cfg.wm_trainer)
        self.policy_trainer = PolicyTrainer(self.wm, self.policy, self.critic, self.lib, cfg.policy_trainer)
        count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
        print(f"[INFO] params: world model {count(self.wm):.2f}M, policy {count(self.policy):.2f}M, critic {count(self.critic):.3f}M", flush=True)

        self.ep_reward_sum = torch.zeros(env.num_envs, device=self.device)
        self.ep_len = torch.zeros(env.num_envs, device=self.device)
        self.ep_max_len = torch.ones(env.num_envs, device=self.device)
        self.max_step_reward = self.command.heads.reward_cfg.max_step_reward
        self.iteration = 0
        self.sim_steps = 0
        self._utd_acc = 0.0
        if cfg.resume is not None:
            self.load(cfg.resume)

    def save(self, name: str = "ckpt_latest.pt") -> None:
        torch.save({"iteration": self.iteration, "sim_steps": self.sim_steps, "utd_acc": self._utd_acc,
                    "wm": self.wm.state_dict(), "policy": self.policy.state_dict(), "critic": self.critic.state_dict(),
                    "wm_opt": self.wm_trainer.opt.state_dict(), "policy_opt": self.policy_trainer.opt.state_dict(),
                    "critic_opt": self.policy_trainer.critic_opt.state_dict(), "bin_return": self.command.bin_return,
                    "bin_memory": self.command.bin_memory}, self.log_dir / name)

    def load(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.wm.load_state_dict(ck["wm"])
        self.policy.load_state_dict(ck["policy"])
        self.critic.load_state_dict(ck["critic"])
        load_optimizer_state(self.wm_trainer.opt, ck["wm_opt"])
        load_optimizer_state(self.policy_trainer.opt, ck["policy_opt"])
        load_optimizer_state(self.policy_trainer.critic_opt, ck["critic_opt"])
        self.command.bin_return.copy_(ck["bin_return"])
        self.command.bin_memory.copy_(ck["bin_memory"])
        self.iteration, self.sim_steps, self._utd_acc = ck["iteration"], ck["sim_steps"], ck["utd_acc"]
        print(f"[INFO] resumed from {path} at iteration {self.iteration}", flush=True)

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        a = self.policy(obs["policy"], obs["goal"])
        if self.helper is not None:
            a = torch.where(self.helper_envs[:, None], self.helper(obs["policy"], obs["goal"]), a)
        return a

    def _reset_episode_bounds(self, ids: torch.Tensor) -> None:
        frame = self.command.frame[ids]
        limit = self.command.time_limit_steps
        self.ep_max_len[ids] = (self.lib.last_frame_of(frame) - frame + 1).float().clamp_max(limit)

    def _collect(self, obs, stats: dict):
        obs, rew, term, tout, _ = self.env.step(self.act(obs))
        self.ep_reward_sum += rew
        self.ep_len += 1
        done = term | tout
        if done.any():
            ids = done.nonzero().squeeze(-1)
            stats["returns"].extend((self.ep_reward_sum[ids] / (self.max_step_reward * self.ep_max_len[ids])).tolist())
            stats["lens"].extend(self.ep_len[ids].tolist())
            stats["failed"].extend(term[ids].float().tolist())
            self.ep_reward_sum[ids] = 0.0
            self.ep_len[ids] = 0.0
            self._reset_episode_bounds(ids)
        self.sim_steps += 1
        return obs

    def run(self) -> None:
        cfg, sch, env = self.cfg, self.cfg.schedule, self.env
        obs, _ = env.reset()
        self._reset_episode_bounds(torch.arange(env.num_envs, device=self.device))
        t_start = time.time()
        timers = {"sim": 0.0, "wm": 0.0, "policy": 0.0}
        agg: dict[str, float] = {}
        agg_n = 0
        stats: dict[str, list[float]] = {"returns": [], "lens": [], "failed": []}
        last_log = time.time()

        t0 = time.perf_counter()
        for _ in range(sch.warmup_sim_steps):
            obs = self._collect(obs, stats)
        torch.cuda.synchronize()
        timers["sim"] += time.perf_counter() - t0

        while self.iteration < (sch.stop_at or sch.total_iterations):
            t0 = time.perf_counter()
            n_steps, self._utd_acc = sim_steps_this_iter(self._utd_acc, sch.updates_per_env_step)
            for _ in range(n_steps):
                obs = self._collect(obs, stats)
            torch.cuda.synchronize()
            timers["sim"] += time.perf_counter() - t0

            lr = cosine_lr(self.iteration, sch.total_iterations, cfg.wm_trainer.lr, sch.lr_final_ratio, sch.lr_decay_fraction)
            self.wm_trainer.set_lr(lr)
            self.policy_trainer.set_lr(lr * cfg.policy_trainer.lr / cfg.wm_trainer.lr)
            t0 = time.perf_counter()
            m_wm = self.wm_trainer.update(self.buffer)
            torch.cuda.synchronize()
            timers["wm"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            m_pi = self.policy_trainer.update(self.buffer)
            torch.cuda.synchronize()
            timers["policy"] += time.perf_counter() - t0
            self.iteration += 1
            for k, v in m_wm.items():
                agg[f"wm/{k}"] = agg.get(f"wm/{k}", 0.0) + v
            for k, v in m_pi.items():
                agg[f"policy/{k}"] = agg.get(f"policy/{k}", 0.0) + v
            agg_n += 1

            if self.iteration % sch.log_interval == 0:
                self._log(agg, agg_n, stats, timers, time.time() - t_start, last_log, lr)
                last_log = time.time()
                agg, agg_n = {}, 0
                stats = {k: [] for k in stats}
                timers = {k: 0.0 for k in timers}
            if self.iteration % sch.checkpoint_interval == 0:
                self.save("ckpt_latest.pt")
                self.save(f"ckpt_{self.iteration:07d}.pt")
            if sch.max_hours is not None and (time.time() - t_start) / 3600 > sch.max_hours:
                print("[INFO] max_hours reached, stopping", flush=True)
                break
        self.save("ckpt_latest.pt")
        self.writer.flush()

    def _log(self, agg, agg_n, stats, timers, elapsed, last_log, lr) -> None:
        it, sch = self.iteration, self.cfg.schedule
        for k, v in agg.items():
            self.writer.add_scalar(k, v / agg_n, it)
        self.writer.add_scalar("lr", lr, it)
        mean = lambda x: sum(x) / len(x) if x else float("nan")  # noqa: E731
        ret, length, failed = mean(stats["returns"]), mean(stats["lens"]), mean(stats["failed"])
        if stats["returns"]:
            self.writer.add_scalar("train/episode_norm_return", ret, it)
            self.writer.add_scalar("train/episode_len", length, it)
            self.writer.add_scalar("train/failed_fraction", failed, it)
        err = self.wm_trainer.online_error(self.buffer, n=1024, k=8) if self.buffer.size > 2048 else None
        if err is not None:
            self.writer.add_scalar("wm/online_nse_1step", float(err[0]), it)
            self.writer.add_scalar("wm/online_nse_8step", float(err[-1]), it)
        for k, v in timers.items():
            self.writer.add_scalar(f"time/{k}_s_per_iter", v / sch.log_interval, it)
        self.writer.add_scalar("time/hours", elapsed / 3600, it)
        self.writer.add_scalar("time/sim_steps", self.sim_steps, it)
        self.writer.add_scalar("sampler/bin_return_mean", float(self.command.bin_return.mean()), it)
        g = lambda key: agg.get(key, float("nan")) / max(agg_n, 1)  # noqa: E731
        print(f"it {it} | {elapsed / 3600:.2f} h | {sch.log_interval / (time.time() - last_log):.2f} it/s | ret {ret:.3f} len {length:.0f} fail {failed:.2f} "
              f"(n={len(stats['returns'])}) | wm nse1 {g('wm/nse_1step'):.4f} nse8 {(float(err[-1]) if err is not None else float('nan')):.4f} acc {g('wm/term_acc'):.3f} | "
              f"imag ret {g('policy/imag_return_undisc'):.3f} surv {g('policy/imag_survival_H'):.3f} gn {g('policy/policy_grad_norm'):.2f} | "
              f"t sim/wm/pi {timers['sim']:.1f}/{timers['wm']:.1f}/{timers['policy']:.1f}s", flush=True)
