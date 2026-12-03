# ImagiDex

**One dexterous-hand policy that tracks a whole library of tool-use motions, trained by backpropagating through a learned world model.**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](docs/data.md)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![mjlab / MuJoCo Warp](https://img.shields.io/badge/sim-mjlab%20%2F%20MuJoCo%20Warp-orange.svg)

ImagiDex trains a single tracking policy for a 26-DoF Wuji Hand 2.1 (20 finger joints and a 6-DoF floating wrist) on
hundreds to thousands of retargeted human hand-object clips from [TACO](https://github.com/leolyliu/TACO-Instructions) (CVPR 2024). The policy is
trained SuperMimic-style: a world model is fitted to simulator transitions, and the policy is optimised by
backpropagating the tracking return through 32 imagined steps of that model (imagined BPTT). The repository also
contains a PPO baseline in the same environment, with the same observations, rewards, terminations and evaluator, and a
small benchmark that compares the two on fixed, checksummed clip libraries by training clock and by simulator steps.

<p align="center"><img src="docs/assets/taco_m_steps.png" width="49%"> <img src="docs/assets/taco_m_clock.png" width="49%"></p>

## What is in the box

- **Learner**: world model + imagined BPTT on mjlab / MuJoCo Warp (`imagidex-train`), and a PPO baseline (rsl_rl,
  `imagidex-train-ppo`) in the identical environment.
- **A strict per-frame tracking criterion**: a clip counts as tracked only if, on *every* frame to the clip end, the
  wrist and the object stay within 5 cm of the reference and the object within 0.8 rad. The policy controls the wrist;
  nothing is replayed from the reference. Training and held-out clips are reported separately.
- **Released data**: 1,846 TACO tool-use clips (117 tools) retargeted to the Wuji Hand 2.1, with collision models of
  every tool. No MANO model or parameters are included.
- **Released policies**: WM and PPO checkpoints for every number in the tables below.
- **Benchmark tooling**: checksummed library manifests, reference quality checks, per-checkpoint learning curves with
  GPU clock and simulator steps, and the success criteria of DexTrack, ManipTrans and QuasiSim computed on the same
  rollouts for comparison.

## Results

All numbers are tracking success in % (training clips / held-out clips) under the strict criterion above, evaluated
from frame 0 with a deterministic policy in 2 worlds per clip. Held-out clips are new motions of tools seen in
training (every tenth clip of each tool), not new tools.

**TACO-L: 1,846 clips, 117 tools, one policy** (3 seeds, mean ± sample std)

| Method | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| WM (ours) | 69.6 / 70.7 | 73.3 / 71.8 | 75.3 / 72.1 | **72.7 ± 2.9 / 71.5 ± 0.7** |
| PPO, default network (512-256-128) | 59.7 / 63.9 | 62.4 / 62.9 | 58.2 / 60.7 | 60.1 ± 2.1 / 62.5 ± 1.6 |
| PPO, policy-sized network (2048-1024-512-256) | 66.4 / 67.1 | – | – | single seed, still improving at 6,000 iterations |

The larger PPO closes much of the gap and had not plateaued, so these runs do not show that WM reaches a higher final
success than a well-sized PPO. What they do show is the sample cost: the large PPO used 5.9 × 10⁸ simulator
transitions in 6,000 iterations, the WM run 0.7 × 10⁸.

**Benchmark libraries: matched budget, same A100, seed 0** (`imagidex/bench/results/*.json`)

| Library | Clips (train + held) | WM | PPO | WM speed-up to 90 % of the lower max: clock / sim steps |
|---|---|---|---|---|
| `taco_m` (6 tools) | 307 + 31 | 90.6 / 80.6 | 89.6 / 80.6 | 1.7× / 14.4× |
| `dextrack_taco` (TACO clips used by DexTrack) | 307 + 33 | 74.4 / 48.5 | 77.7 / 39.4 | 1.6× / 10.2× |

On these libraries WM and PPO end at similar success; WM gets there with an order of magnitude fewer simulator
transitions, but only 1.0–1.7× less GPU time, because each WM iteration also trains the model and backpropagates
through it. Budget: WM 24,000 iterations × 1,024 worlds, PPO 6,000 iterations × 4,096 worlds × 24 steps.

## Install

Linux with an NVIDIA GPU (tested on A100 and L40S, CUDA 13 wheels) and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/FlappyBob/ImagiDex && cd ImagiDex
uv sync                                   # Python 3.12 env with the pinned mjlab / MuJoCo Warp / torch versions
source .venv/bin/activate
bash scripts/fetch_assets.sh              # Wuji Hand MJCFs (wuji-description, MIT), hash-checked
python scripts/download_data.py           # TACO references + tool models (~850 MB) and checkpoints, hash-checked
imagidex-bench check taco_m dextrack_taco # every reference and tool model against the manifests
```

`torch.compile` needs the Python headers (`python3.12-dev` or a uv-managed Python). Paths can be moved with
`IMAGIDEX_DATA`, `IMAGIDEX_ASSETS`, `IMAGIDEX_LOGS` (see `src/imagidex/paths.py`).

## Quickstart

Evaluate a released policy (a few minutes on one GPU for `taco_m`, longer for all of TACO-L):

```bash
imagidex-eval wm  checkpoints/bench_taco_m_wm_policy.pt --dataset bench:taco_m --tag wm_taco_m
imagidex-eval ppo checkpoints/bench_taco_m_ppo.pt       --dataset bench:taco_m --tag ppo_taco_m
imagidex-eval wm  checkpoints/taco_l_s0_wm_policy.pt    --dataset taco_l       --tag wm_taco_l_s0 --save-states
imagidex-render outputs/rollouts/wm_taco_l_s0_states.npz --labels wm --clips <clip name>   # reference | policy video
```

Train (times measured on one A100-80GB):

```bash
imagidex-train     --run wm_taco_m  --dataset bench:taco_m --num-envs 1024 --iterations 40000 --stop-at 24000   # ~5.4 h
imagidex-train-ppo --run ppo_taco_m --dataset bench:taco_m --num-envs 4096 --iterations 6000                    # ~7.0 h
imagidex-train     --run wm_taco_l  --dataset taco_l --iterations 40000                                         # TACO-L
```

Learning curves and the WM-vs-PPO figure:

```bash
imagidex-bench-curve wm  wm_taco_m  --lib taco_m      # evaluates every saved checkpoint -> runs/bench/taco_m/wm/curve.csv
imagidex-bench-curve ppo ppo_taco_m --lib taco_m
imagidex-plot taco_m                                   # -> runs/bench/taco_m/plot/
imagidex-plot --from-json taco_m dextrack_taco         # redraw the published curves
```

More in [docs/reproduce.md](docs/reproduce.md) (every table entry with its command), [docs/benchmark.md](docs/benchmark.md)
(libraries, protocol, QC, paper criteria) and [docs/data.md](docs/data.md) (data format and licences).

## Model zoo

Released with [v0.1.0](https://github.com/FlappyBob/ImagiDex/releases/tag/v0.1.0); `python scripts/download_data.py --what checkpoints`.

| File | Library | Method | Train / held (%) |
|---|---|---|---|
| `taco_l_s{0,1,2}_wm_policy.pt` | TACO-L | WM | see TACO-L table |
| `taco_l_s{0,1,2}_ppo.pt` | TACO-L | PPO (default network) | see TACO-L table |
| `taco_l_s0_ppo_big.pt` (+ `_hp.json`) | TACO-L | PPO (2048-1024-512-256) | 66.4 / 67.1 |
| `taco_l_s0_wm_full.pt` | TACO-L | WM with world model and critic, for extending imagination | 69.6 / 70.7 |
| `bench_taco_m_{wm_policy,ppo}.pt` | `taco_m` | WM / PPO | 90.6 / 80.6, 89.6 / 80.6 |
| `bench_dextrack_taco_{wm_policy,ppo}.pt` | `dextrack_taco` | WM / PPO | 74.4 / 48.5, 77.7 / 39.4 |

Status (v0.1.0): the numbers above come from the original evaluation runs. Re-evaluation of every released checkpoint
with this exact code release, on the released data, is in progress; results will be added here.

`*_wm_policy.pt` files hold the policy weights and config only; `*_wm_config.json` is the training config of the run;
`*_ppo*.pt` are rsl_rl checkpoints (a non-default PPO network is described by the `<name>_hp.json` next to it, which
the loader picks up). Every `.pt` file loads with `torch.load(..., weights_only=True)`.

## How this relates to other work

ImagiDex builds on [SuperMimic](https://arxiv.org/abs/2610.28480) (learned world model + imagined BPTT for humanoid
motion tracking) and its open reproduction [SuperMimic-Rep](https://github.com/LaoYang1994/SuperMimic-Rep), from which
the world-model, imagination and training code is adapted (MIT). Two concurrent papers apply the same idea to dexterous
hands, with different settings:

| | Hand / wrist | Data | Success criterion | Training code |
|---|---|---|---|---|
| **ImagiDex** | Wuji Hand 2.1, wrist controlled by the policy | TACO tool use, 1,846 clips | per frame, wrist and object 5 cm, object 0.8 rad | this repository |
| [DexMimicAnything](https://arxiv.org/abs/2611.39288) | Wuji Hand 2, wrist follows the reference | own in-hand dataset | per frame, object only, 50 mm / 45° | not released at the time of writing |
| [Dexify](https://arxiv.org/abs/2611.41056) | XHAND and others | 26,748 clips incl. TACO | clip-mean errors, no early termination | not released at the time of writing |

Numbers across these papers are not comparable: tasks, criteria and data differ. The paper criteria of DexTrack,
ManipTrans and QuasiSim can be computed on our rollouts with `imagidex-paper-metrics` and `imagidex-bench-curve --criteria`.

## Limitations

- Simulation only; no sim-to-real.
- Held-out clips are new motions of seen tools; generalisation to unseen tools is not evaluated.
- The benchmark libraries have one seed per method; `taco_m` and `dextrack_taco` held-out sets have 31 and 33 clips
  (one clip ≈ 3 points).
- PPO is the only model-free baseline here; the PPO network size matters (see the TACO-L table).
- Every released reference is flagged by the reference QC: the retargeted hand sits 10–20 mm into the table in most
  clips, and replaying a reference open-loop never reaches the clip end. The flags are reported, the clips are kept.
- The retargeting code that produced the references is not part of this release.

## Citation

If you use the code, data or checkpoints, please cite this repository (see [CITATION.cff](CITATION.cff)), SuperMimic,
and TACO.

## Acknowledgements and licences

Code: MIT ([LICENSE](LICENSE)); world-model, imagination and training modules adapted from SuperMimic-Rep (MIT,
[LICENSES/SuperMimic-Rep.txt](LICENSES/SuperMimic-Rep.txt)). Released references and tool models are derived from
TACO and shared under CC BY 4.0 ([docs/data.md](docs/data.md)). Hand models: [wuji-description](https://github.com/wuji-technology/wuji-description)
(MIT, fetched, not redistributed). Built on [mjlab](https://github.com/mujocolab/mjlab),
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
