"""PPO baseline in the same environment, for comparison with the world-model policy.

Same references, rewards, terminations, observations and domain randomization. The Gaussian policy replaces the action
noise. Network and algorithm settings are mjlab's G1 tracking baseline, except a smaller initial action std: 1.0 would
move the wrist target 1 cm per step at random and shake every grasp.

    imagidex-train-ppo --run ppo_taco_m --dataset taco_m --num-envs 4096 --iterations 6000
    imagidex-train-ppo --run ppo_taco_m --dataset taco_m --eval logs/ppo_taco_m/model_5999.pt

Logs and checkpoints (model_<it>.pt, every 500 iterations) go to $IMAGIDEX_LOGS/<run>/ (default logs/<run>/).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper
from tensordict import TensorDict

from imagidex.envs import datasets
from imagidex.envs.grasp_env import GraspEnvArgs, make_env
from imagidex.paths import LOGS, OUTPUTS

# The baseline's settings; a run that changes any of them stores the changes in <run>/ppo_hp.json (see run_hp).
PPO_DEFAULTS = {"hidden": (512, 256, 128), "init_std": 0.5, "lr": 1.0e-3, "desired_kl": 0.01, "entropy": 0.005}


def run_hp(log_dir: Path) -> dict:
    """Hyper-parameters a run was trained with that differ from PPO_DEFAULTS ({} for the baseline runs)."""
    p = Path(log_dir) / "ppo_hp.json"
    return json.loads(p.read_text()) if p.exists() else {}


def runner_cfg(iterations: int, seed: int, hp: dict | None = None) -> RslRlOnPolicyRunnerCfg:
    h = {**PPO_DEFAULTS, **(hp or {})}
    hidden = tuple(h["hidden"])
    return RslRlOnPolicyRunnerCfg(
        seed=seed,
        actor=RslRlModelCfg(hidden_dims=hidden, activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": h["init_std"], "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=hidden, activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=h["lr"], schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=h["desired_kl"], entropy_coef=h["entropy"]),
        obs_groups={"actor": ("policy", "goal"), "critic": ("policy", "goal")},
        experiment_name="grasp", num_steps_per_env=24, max_iterations=iterations, save_interval=500, logger="tensorboard", upload_model=False,
    )


def train_args(d: datasets.Dataset, num_envs: int, seed: int, residual: bool = False) -> GraspEnvArgs:
    return GraspEnvArgs(clips=d.train, object_dirs=d.object_dirs, num_envs=num_envs, action_noise_std=0.0, record_transitions=False, seed=seed,
                        z_offset=d.z_offset, episode_length_s=d.episode_length_s, physics=d.physics, residual_action=residual)


def resolve_hp(log_dir: Path, overrides: dict) -> dict:
    """Settings that differ from PPO_DEFAULTS: the run's stored ones (a resumed run keeps them) updated by ``overrides``,
    stored in <run>/ppo_hp.json when there are any."""
    hp = {**run_hp(log_dir), **overrides}
    if hp:
        (Path(log_dir) / "ppo_hp.json").write_text(json.dumps(hp))
    return hp


def make_runner(env_args: GraspEnvArgs, log_dir: Path, iterations: int, seed: int, hp: dict, device: str,
                wrapper: Callable = RslRlVecEnvWrapper) -> MjlabOnPolicyRunner:
    """Training runner on a fresh environment. ``wrapper`` turns the environment into the rsl_rl VecEnv (bench: one that
    adds a frozen base policy's action)."""
    return MjlabOnPolicyRunner(wrapper(make_env(env_args, device=device)), asdict(runner_cfg(iterations, seed, hp)), str(log_dir), device)


def zero_actor_output(runner) -> None:
    """Zero the last linear layer of the actor: with residual actions the initial mean policy plays the reference back."""
    last = [m for m in runner.alg.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    print(f"[INFO] zeroed actor output layer {tuple(last.weight.shape)}", flush=True)


def load_policy(checkpoint: Path, d: datasets.Dataset, device: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """The checkpoint's mean action as ``act(policy obs, goal obs)``. The runner needs an environment to build its
    networks, so a small one is made and closed again."""
    checkpoint = Path(checkpoint)
    sibling = checkpoint.with_name(f"{checkpoint.stem}_hp.json")  # released files: <name>.pt + <name>_hp.json
    hp = json.loads(sibling.read_text()) if sibling.exists() else run_hp(checkpoint.parent)
    probe = RslRlVecEnvWrapper(make_env(train_args(d, len(d.object_dirs) * 2, 0)))
    runner = MjlabOnPolicyRunner(probe, asdict(runner_cfg(1, 0, hp)), None, device)
    runner.load(str(checkpoint), map_location=device)
    model = runner.get_inference_policy(device)
    probe.env.close()

    def act(policy_obs: torch.Tensor, goal_obs: torch.Tensor) -> torch.Tensor:
        return model(TensorDict({"policy": policy_obs, "goal": goal_obs}, batch_size=[policy_obs.shape[0]]))

    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ppo")
    ap.add_argument("--dataset", default="taco_m", choices=datasets.NAMES)
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iterations", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=Path, help="continue training from this checkpoint")
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--conditions", nargs="+", default=["clean", "noisy"])
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--residual", action="store_true", help="actions are corrections on the reference; the actor output starts at zero")
    ap.add_argument("--hidden", type=int, nargs="+", help="actor and critic hidden sizes (default 512 256 128)")
    ap.add_argument("--init-std", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--desired-kl", type=float)
    ap.add_argument("--entropy", type=float)
    a = ap.parse_args()
    d = datasets.load(a.dataset, tuple(a.objects) if a.objects else None)
    log_dir = LOGS / a.run
    log_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    if a.eval is None:
        hp = {k: v for k, v in {"hidden": a.hidden, "init_std": a.init_std, "lr": a.lr, "desired_kl": a.desired_kl, "entropy": a.entropy}.items() if v is not None}
        hp = resolve_hp(log_dir, hp)  # a resumed run keeps its settings
        print(f"[INFO] PPO settings: {({**PPO_DEFAULTS, **hp})}, {a.num_envs} envs, seed {a.seed}", flush=True)
        (log_dir / "num_envs").write_text(f"{a.num_envs}\n")  # read by imagidex-bench-curve (sim steps)
        if torch.cuda.is_available():
            with open(log_dir / "gpu.txt", "a") as f:
                f.write(torch.cuda.get_device_name(0) + "\n")
        runner = make_runner(train_args(d, a.num_envs, a.seed, a.residual), log_dir, a.iterations, a.seed, hp, device)
        if a.resume:
            runner.load(str(a.resume), map_location=device)
        elif a.residual:
            zero_actor_output(runner)
        runner.learn(a.iterations)
        return

    from imagidex.eval.policy_eval import base_args, conditions, evaluate, report
    act = load_policy(a.eval, d, device)
    out = OUTPUTS / "policy" / a.run
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    all_conditions = {k: replace(v, residual_action=a.residual) for k, v in conditions(base_args(d, a.repeats), d).items()}
    for name in a.conditions:
        df = evaluate(all_conditions[name], act, [], out)
        df["condition"] = name
        tables.append(df)
        df.to_csv(out / f"{a.eval.stem}_{name}.csv", index=False)
    report(tables, [Path(c.path).stem for c in d.held_out])


if __name__ == "__main__":
    main()
