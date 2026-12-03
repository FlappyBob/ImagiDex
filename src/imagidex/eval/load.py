"""Load a trained policy as ``act(policy obs, goal obs) -> action``, whichever learner wrote the checkpoint.

World-model (WM) checkpoints come in two forms, both holding the policy under ``"policy"``:
    training checkpoints   logs/<run>/ckpt_*.pt, with the world model, critic and optimiser states; the run's
                           config.json next to it says whether the policy uses the low-pass action head
    released policies      *_wm_policy.pt, the policy alone plus ``"policy_cfg"``; loads with weights_only=True
PPO checkpoints are rsl_rl's model_*.pt (released as *_ppo.pt), rebuilt through the mjlab runner.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def detect_kind(checkpoint: Path) -> str:
    ck = _load(checkpoint, "cpu")
    if "policy" in ck:
        return "wm"
    if "actor_state_dict" in ck or "model_state_dict" in ck:
        return "ppo"
    raise ValueError(f"{checkpoint}: neither a WM nor an rsl_rl PPO checkpoint (keys {list(ck)[:8]})")


def _load(checkpoint: Path, device: str) -> dict:
    try:
        return torch.load(checkpoint, map_location=device, weights_only=True)
    except Exception:  # training checkpoints hold numpy arrays and optimiser states: only load files you trust
        return torch.load(checkpoint, map_location=device, weights_only=False)


def load_wm_policy(checkpoint: Path, device: str = "cuda:0"):
    """The WM policy module of a training checkpoint or a released policy file, in eval mode."""
    from imagidex.policy.nets import Policy, PolicyCfg

    checkpoint = Path(checkpoint)
    ck = _load(checkpoint, device)
    cfg = PolicyCfg()
    if "policy_cfg" in ck:
        for k, v in ck["policy_cfg"].items():
            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
    else:
        run_cfg = checkpoint.parent / "config.json"
        if run_cfg.exists():  # runs may use the low-pass action head (--action-ema)
            cfg.action_ema = float(json.loads(run_cfg.read_text()).get("policy", {}).get("action_ema", 0.0))
    policy = Policy(cfg).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    policy.sim_steps = int(ck["sim_steps"]) if "sim_steps" in ck else None
    return policy


def load_act(kind: str, checkpoint: Path, d, device: str = "cuda:0"):
    """``act(policy obs, goal obs)`` of a checkpoint; ``d`` is the dataset (PPO builds its networks on a small env)."""
    if kind == "auto":
        kind = detect_kind(checkpoint)
    if kind == "wm":
        return load_wm_policy(checkpoint, device)
    from imagidex.ppo import load_policy

    return load_policy(Path(checkpoint), d, device)
