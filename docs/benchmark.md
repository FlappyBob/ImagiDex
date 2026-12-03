# Benchmark

The benchmark trains the same two learners (WM: world model + imagined BPTT; PPO) on fixed clip libraries and records,
for every saved checkpoint, the training clock, the simulator steps and the tracking success. Figures are named after the
data, not a method: "TACO clips used by DexTrack" means DexTrack's clip selection, retargeted to the Wuji Hand and
trained with our learners. Results of the original methods, on their own hands, simulators and criteria, are not drawn on
the same axes.

## Libraries

| Library | Clips (train + held) | Status | Notes |
|---|---|---|---|
| `taco_m` | 338 = 307 + 31 | ready | 6 tools; same data and split as the TACO-M results |
| `dextrack_taco` | 340 = 307 + 33 | ready | 340 clips drawn by hash from the 1,048 TACO-L clips whose TACO sequence is in DexTrack's 1,555-clip TACO release; 78 tools |
| `grab` | – | needs data | GRAB clips used by DexTrack; needs the GRAB MANO data (licence) |
| `oakink2` | – | needs data | OakInk-V2 clips used by ManipTrans; needs OakInk-V2 (licence) and two hands |
| `taco_bimanual` | – | needs two hands | TACO with the left hand and target object |

`imagidex-bench list` prints this table; `imagidex-bench check <lib>` recomputes every SHA-256 in
`src/imagidex/bench/manifests/<lib>.csv` against your data. A manifest fixes the clips, their split and the checksums of
every reference file and tool folder, so a rerun can prove it trains on the same data.

## Protocol (identical for every library, one seed)

- **WM** (`imagidex-train`): 1,024 worlds, cosine learning-rate schedule over 40,000 iterations, stopped at 24,000,
  checkpoint every 2,000.
- **PPO** (`imagidex-train-ppo`): default network 512-256-128, 4,096 worlds, 24 steps per world per iteration,
  6,000 iterations, checkpoint every 500.
- **Evaluation** (`imagidex-bench-curve`, the same evaluator as `imagidex-eval`): clean condition (no observation or
  action noise, no domain randomisation), deterministic policy, 2 worlds per clip, every clip from frame 0. A world
  fails at the first frame where the wrist or the object is more than 5 cm from the reference or the object is rotated
  more than 0.8 rad from it; it succeeds if it reaches the clip end. Training and held-out clips are reported
  separately; held-out clips are new motions of tools seen in training.
- **Training clock**: training only, no evaluation. WM: tensorboard `time/hours` (process time including
  `torch.compile`; resumed segments are stitched, work lost to a crash is not counted). PPO: the sum of rsl_rl's
  per-iteration collection and learning time (excludes the ~1 min environment build).
- **Simulator steps**: environment transitions = vectorised steps × number of worlds.
- WM and PPO of one library run on the same GPU model, so their clocks compare.

## Running it

```bash
imagidex-bench check taco_m
imagidex-qc kinematic taco_m --workers 8 && imagidex-qc replay taco_m && imagidex-qc report taco_m
imagidex-train     --run bench_taco_m_wm_s0  --dataset bench:taco_m --num-envs 1024 --iterations 40000 --stop-at 24000 --seed 0
imagidex-train-ppo --run bench_taco_m_ppo_s0 --dataset bench:taco_m --num-envs 4096 --iterations 6000 --seed 0
imagidex-bench-curve wm  bench_taco_m_wm_s0  --lib taco_m
imagidex-bench-curve ppo bench_taco_m_ppo_s0 --lib taco_m
imagidex-plot taco_m
```

A training command run again with `--resume` continues from a checkpoint (WM: `--resume logs/<run>/ckpt_latest.pt`;
PPO: `--resume logs/<run>/model_<it>.pt --iterations <remaining>`); `imagidex-bench-curve` caches every evaluated
checkpoint under `runs/bench/<lib>/<method>/eval/` and only evaluates new ones. `examples/slurm/bench.sbatch` runs
the whole chain for one library on a Slurm cluster.

## Figures and speed-ups

`imagidex-plot <lib>` draws success against training clock and against simulator steps (log axes), training clips solid
and held-out clips dashed. The speed-up at equal success is the time (or steps) PPO first needs to reach a success
level divided by the time WM first needs, with linear interpolation between checkpoints, at 50 % and 90 % of the lower
of the two curves' maxima and at PPO's best. A grey dotted line shows the PPO curve shifted 1000× to the left, for
scale only.

## Reference quality checks

`imagidex-qc` runs two passes over every clip; nothing is dropped, flagged clips stay in training and evaluation and are
listed in `runs/bench/<lib>/qc/flagged.md`.

- **Kinematic** (CPU, every second frame, no physics): deepest hand-object and hand-table penetration, fraction of
  frames where the tool is off its support with no hand within 1 cm, largest finger-joint excursion beyond the MJCF
  limits. Flags: penetration > 10 mm, unsupported > 5 %, limits > 0.05 rad.
- **Open-loop replay** (GPU, training simulator): the residual action space with a zero action, i.e. the wrist is
  driven to the reference pose and the fingers to the reference angles every step, under the per-frame criterion.
  Failing it says the reference cannot simply be copied, not that a policy cannot track it.

## Other papers' success criteria

`imagidex-bench-curve ... --criteria ours,dextrack,maniptrans,quasisim` (or `imagidex-paper-metrics` for one
checkpoint) plays every clip once more without early termination and scores it with the clip-mean criteria of
DexTrack (ICLR 2025), ManipTrans (CVPR 2025) and QuasiSim (ECCV 2024), as stated in those papers. Their hand keypoints
are human (MANO) joints compared with robot joints; ours are robot joints and fingertips compared with the retargeted
robot reference, so the numbers are indicative, not a reproduction of their tables.
