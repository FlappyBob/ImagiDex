# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Grasp tracking environment on mjlab: Hand 2.1 with a free wrist, one object, a table, one reference per episode.

Observations, rewards and terminations all come from the state the replay buffer records, through the same functions the
imagined rollouts use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg, VariantEntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from imagidex.data.recorder import ReplayRecorderCfg
from imagidex.envs.actions import GraspActionCfg
from imagidex.envs.command import GraspCommand, GraspCommandCfg
from imagidex.envs.context import SimContext
from imagidex.envs.library import ClipSource, MotionLibrary, load_clip, object_descriptor
from imagidex.envs.rewards import GraspRewardCfg
from imagidex.hand import checked
from imagidex.kinematics.hand_fk import HandKinematics, hand_only_model
from imagidex.paths import HAND21_MJCF, HAND21_MJCF_SHA256
from imagidex.scene import PhysicsCfg, add_object, edit_hand
from imagidex.world_model.heads import OBS_NOISE_HALF, OBS_TERMS, AnalyticHeads, analytic_observation, goal_observation

COMMAND = "reference"
HALF_WIDTHS = {}
_start = 0
for _name, _dim in OBS_TERMS:
    HALF_WIDTHS[_name] = (_start, _start + _dim, float(OBS_NOISE_HALF[_start]))
    _start += _dim

# 5 ms, few solver iterations; elliptic cone and impratio 10 are what keep the grip.
PHYSICS = PhysicsCfg(timestep=0.005, impratio=10.0, max_hull_verts=32, self_collision=False, merge_small_parts=True)
CCD_ITERATIONS = 12


class QuietSimulationCfg(SimulationCfg):
    """Disables MuJoCo Warp's per-step overflow printf, a kernel build-time constant set before the graphs are captured."""

    def apply_wp_opt(self, wp_opt) -> None:
        super().apply_wp_opt(wp_opt)
        wp_opt.warn_overflow = 0


def hand_spec(physics: PhysicsCfg) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(checked(HAND21_MJCF, HAND21_MJCF_SHA256)))
    edit_hand(spec, physics, moving_wrist=True)
    # Start clear of the table and the object: mjlab sizes contact buffers against this pose, and the weld reads its
    # relative pose from it, so the target starts at the same place.
    spec.body("r_mount").pos = spec.body("wrist_target").pos = (0.0, 0.0, 0.5)
    return spec


def object_spec(object_dir: Path, physics: PhysicsCfg, hand_only: bool = False) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    add_object(spec, object_dir, physics)
    spec.body("object").pos = (0.3, 0.3, 0.1)
    if hand_only:  # no contacts and no weight: the object floats where the reset put it
        for geom in spec.geoms:
            geom.contype = geom.conaffinity = 0
        spec.body("object").gravcomp = 1.0
    return spec


def _cmd(env) -> GraspCommand:
    return env.command_manager.get_term(COMMAND)


def _observation(env, start: int, stop: int) -> torch.Tensor:
    cmd = _cmd(env)
    return analytic_observation(cmd.state(), env.action_manager.action, env._context.read(), cmd.library.default_joint_pos)[:, start:stop]


def goal(env, noise: bool) -> torch.Tensor:
    cmd = _cmd(env)
    s = cmd.state()
    w = cmd.library.goal_window(cmd.frame, cmd.cfg.future_frames)
    u = torch.rand(env.num_envs, cmd.cfg.future_frames, 18, device=env.device) if noise else None
    return goal_observation(w["jp"], w["jv"], w["root_pos"], w["root_quat"], w["obj_pos"], w["obj_quat"], s[:, 0:3], s[:, 3:7], s[:, 27:30], s[:, 30:34], cmd.world_descriptor, u)


def tracking_reward(env) -> torch.Tensor:
    cmd = _cmd(env)
    return cmd.heads.reward(cmd.state(), env.action_manager.action, env.action_manager.prev_action, cmd.reference)["total"]


def too_far(env) -> torch.Tensor:
    cmd = _cmd(env)
    f = cmd.heads.termination_features(cmd.state(), cmd.reference)
    return (f > cmd.heads.thresholds).any(-1)  # TERMINATION_THRESHOLDS unless the reward cfg sets its own


def reference_end(env) -> torch.Tensor:
    return _cmd(env).clip_end


@dataclass
class GraspEnvArgs:
    clips: list[ClipSource]
    object_dirs: dict[str, str]  # object name -> directory; order fixes the object indices
    offset_clips: list[ClipSource] | None = None  # clips that define the action offset; held-out evaluation keeps the training set's
    num_envs: int = 1024
    history_length: int = 10
    future_frames: int = 10
    episode_length_s: float = 6.0
    z_offset: float = 0.0  # lifts references that were recorded relative to nothing clear of the plane
    hold_frames: int = 50  # each clip's last frame held at rest for 1 s, where the reward pays the goal bonus
    action_noise_std: float = 0.1
    residual_action: bool = False  # PPO: actions are corrections on the reference (envs/actions.py)
    obs_noise: bool = True
    reset_noise: bool = True
    domain_randomization: bool = True
    sampling_mode: str = "return"
    replay_capacity: int = 1000
    record_transitions: bool = True
    seed: int | None = 0
    physics: PhysicsCfg = PHYSICS
    ccd_iterations: int = CCD_ITERATIONS
    world_object: list[int] | None = field(default=None)  # explicit object per world; default shares worlds by clip frames
    reward: GraspRewardCfg | None = None  # reward weights for the simulator and the imagined rollouts; None = GraspRewardCfg()
    hand_only: bool = False  # bench imitator (ManipTrans stage 1): the object has no contacts and no weight


def worlds_by_frames(a: GraspEnvArgs) -> list[int]:
    """Object index per world, in proportion to how many reference frames each object has."""
    if a.world_object is not None:
        return list(a.world_object)
    names = list(a.object_dirs)
    frames = np.zeros(len(names))
    for clip in a.clips:
        frames[names.index(clip.object)] += len(load_clip(clip.path)["joints"])
    ideal = frames / frames.sum() * a.num_envs
    counts = np.maximum(np.floor(ideal).astype(int), 1)
    for i in np.argsort(counts - ideal)[: a.num_envs - counts.sum()]:
        counts[i] += 1
    return np.repeat(np.arange(len(names)), counts).tolist()[: a.num_envs]


def make_assets(a: GraspEnvArgs):
    """(device, joint limits) -> (library, heads, descriptors), for the command term to call once the robot exists."""

    def build(device, joint_limits: torch.Tensor):
        model = hand_only_model(str(HAND21_MJCF))
        fk = HandKinematics(model, device=device)
        names = list(a.object_dirs)
        keypoints = np.stack([np.load(Path(a.object_dirs[n]) / "keypoints.npy") for n in names])
        lib = MotionLibrary(a.clips, names, model, fk, device, keypoints, z_offset=a.z_offset, hold_frames=a.hold_frames)
        if a.offset_clips is not None:
            lib.default_joint_pos = MotionLibrary(a.offset_clips, names, model, fk, device, keypoints, z_offset=a.z_offset).default_joint_pos
        descriptors = torch.as_tensor(np.stack([object_descriptor(Path(a.object_dirs[n])) for n in names]), device=device)
        return lib, AnalyticHeads(fk, joint_limits, lib.targets, a.reward if a.reward is not None else GraspRewardCfg()), descriptors

    return build


def object_entity(a: GraspEnvArgs, assignment: list[int]) -> EntityCfg:
    specs = {name: partial(object_spec, Path(path), a.physics, a.hand_only) for name, path in a.object_dirs.items()}
    init = EntityCfg.InitialStateCfg(pos=(0.3, 0.3, 0.1))
    if len(specs) == 1:
        return EntityCfg(spec_fn=next(iter(specs.values())), init_state=init)
    return VariantEntityCfg(variants=specs, assignment=lambda n: assignment[:n], init_state=init)


def make_env_cfg(a: GraspEnvArgs) -> ManagerBasedRlEnvCfg:
    noise = (lambda half: Unoise(n_min=-half, n_max=half)) if a.obs_noise else (lambda half: None)
    terms = {}
    for name, (start, stop, half) in HALF_WIDTHS.items():
        terms[name] = ObservationTermCfg(func=_observation, params={"start": start, "stop": stop}, noise=noise(half) if half > 0 else None)
    observations = {
        "policy": ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=a.obs_noise,
                                      history_length=a.history_length, flatten_history_dim=True),
        "goal": ObservationGroupCfg(terms={"goal": ObservationTermCfg(func=goal, params={"noise": a.obs_noise})},
                                    concatenate_terms=True, enable_corruption=False),
    }
    events: dict[str, EventTermCfg] = {}
    if a.domain_randomization:
        obj_geoms = SceneEntityCfg("object", geom_names=(".*",))
        obj_body = SceneEntityCfg("object", body_names=(".*",))
        events["object_friction"] = EventTermCfg(mode="startup", func=dr.geom_friction, params={
            "asset_cfg": obj_geoms, "operation": "abs", "ranges": (0.7, 1.2), "shared_random": True})
        events["object_com"] = EventTermCfg(mode="startup", func=dr.body_com_offset, params={
            "asset_cfg": obj_body, "operation": "add", "ranges": {0: (-0.005, 0.005), 1: (-0.005, 0.005), 2: (-0.005, 0.005)}})
        events["object_mass"] = EventTermCfg(mode="startup", func=dr.body_mass, params={
            "asset_cfg": obj_body, "operation": "scale", "ranges": (0.8, 1.2)})
        events["encoder_bias"] = EventTermCfg(mode="startup", func=dr.encoder_bias, params={
            "asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)})
    recorders = {"replay": ReplayRecorderCfg(params={"capacity": a.replay_capacity})} if a.record_transitions else {}
    robot = EntityCfg(spec_fn=lambda: hand_spec(a.physics),
                      init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
                      articulation=EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(target_names_expr=(r"r_.*(flex|abd|mcp|pip|dip|ip)$",)),)))
    assignment = worlds_by_frames(a)
    obj = object_entity(a, assignment)
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=a.num_envs, env_spacing=0.0, entities={"robot": robot, "object": obj}),
        observations=observations,
        actions={"grasp": GraspActionCfg(entity_name="robot", noise_std=a.action_noise_std, command_name=COMMAND, residual=a.residual_action)},
        commands={COMMAND: GraspCommandCfg(assets_fn=make_assets(a), world_object_fn=lambda n: assignment[:n], future_frames=a.future_frames,
                                           sampling_mode=a.sampling_mode, reset_noise=a.reset_noise)},  # type: ignore[arg-type]
        events=events,
        rewards={"tracking": RewardTermCfg(func=tracking_reward, weight=1.0)},
        terminations={
            "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
            "reference_end": TerminationTermCfg(func=reference_end, time_out=True),
            "too_far": TerminationTermCfg(func=too_far),
        },
        recorders=recorders,
        viewer=ViewerConfig(distance=0.6, elevation=-20.0, azimuth=120.0),
        sim=QuietSimulationCfg(nconmax=96, njmax=300, mujoco=MujocoCfg(
            timestep=a.physics.timestep, cone="elliptic", impratio=a.physics.impratio, iterations=10, ls_iterations=20,
            ccd_iterations=a.ccd_iterations)),
        decimation=round(0.02 / a.physics.timestep),
        episode_length_s=a.episode_length_s,
        scale_rewards_by_dt=False,
        seed=a.seed,
    )


class GraspEnv(ManagerBasedRlEnv):
    """Adds the context the observations read; it must exist before the first observation."""

    def load_managers(self) -> None:
        self._context = SimContext(self)
        super().load_managers()


def make_env(a: GraspEnvArgs, device: str = "cuda:0") -> GraspEnv:
    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()
    return GraspEnv(make_env_cfg(a), device=device)
