# Reproducing the tables

GPU training is not bit-for-bit deterministic, so a rerun lands near, not on, the published numbers. For scale: three
WM seeds on TACO-L spread from 69.6 % to 75.3 % (training clips). Evaluating a released checkpoint is close to
deterministic; small differences can come from GPU kernels.

## Evaluate the released checkpoints

```bash
python scripts/download_data.py
for s in 0 1 2; do
  imagidex-eval wm  checkpoints/taco_l_s${s}_wm_policy.pt --dataset taco_l --tag taco_l_s${s}_wm
  imagidex-eval ppo checkpoints/taco_l_s${s}_ppo.pt       --dataset taco_l --tag taco_l_s${s}_ppo
done
imagidex-eval wm  checkpoints/bench_taco_m_wm_policy.pt        --dataset bench:taco_m        --tag bench_taco_m_wm
imagidex-eval ppo checkpoints/bench_taco_m_ppo.pt              --dataset bench:taco_m        --tag bench_taco_m_ppo
imagidex-eval wm  checkpoints/bench_dextrack_taco_wm_policy.pt --dataset bench:dextrack_taco --tag bench_dextrack_taco_wm
imagidex-eval ppo checkpoints/bench_dextrack_taco_ppo.pt       --dataset bench:dextrack_taco --tag bench_dextrack_taco_ppo
```

Each prints the mean success per split and writes per-world rows to `outputs/rollouts/<tag>.csv`.

## Train from scratch

| Table entry | Command | Time (1 × A100-80GB) |
|---|---|---|
| TACO-L WM, seed s | `imagidex-train --run taco_l_wm_s$s --dataset taco_l --iterations 40000 --seed $s` | see note |
| TACO-L PPO (default), seed s | `imagidex-train-ppo --run taco_l_ppo_s$s --dataset taco_l --num-envs 4096 --iterations 6000 --seed $s` | see note |
| TACO-L PPO (policy-sized) | `imagidex-train-ppo --run taco_l_ppo_big --dataset taco_l --num-envs 4096 --iterations 6000 --hidden 2048 1024 512 256` | see note |
| `taco_m` WM | `imagidex-train --run bench_taco_m_wm_s0 --dataset bench:taco_m --num-envs 1024 --iterations 40000 --stop-at 24000` | 5.4 h |
| `taco_m` PPO | `imagidex-train-ppo --run bench_taco_m_ppo_s0 --dataset bench:taco_m --num-envs 4096 --iterations 6000` | 7.0 h |
| `dextrack_taco` WM | same as `taco_m` with `bench:dextrack_taco` | 6.7 h training clock |
| `dextrack_taco` PPO | same as `taco_m` with `bench:dextrack_taco` | 10.6 h training clock |

Then evaluate the last checkpoint with `imagidex-eval` (as above), or every checkpoint with `imagidex-bench-curve`
and draw the figures with `imagidex-plot` (see [benchmark.md](benchmark.md)).

Note: the TACO-L seed-0 runs were trained on an RTX 6000 Ada with the code this release was cut from; seeds 1 and 2 on
A100s. The TACO-L numbers were all evaluated with the evaluator in this repository (`imagidex-eval`).
