#!/bin/bash
# One benchmark library end to end on one GPU: checksums, WM and PPO training, learning curves, figures.
# Fill in the account / partition / GPU lines for your cluster, then:
#   sbatch examples/slurm/bench.sbatch taco_m
#SBATCH --job-name=imagidex-bench
#SBATCH --time=24:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=logs/slurm/%x-%j.out
##SBATCH --account=<your account>
set -euo pipefail
LIB=${1:?library, e.g. taco_m}
SEED=${2:-0}
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
mkdir -p logs/slurm

imagidex-bench check "$LIB"
WM=bench_${LIB}_wm_s$SEED
PPO=bench_${LIB}_ppo_s$SEED
R=(); [ -f "logs/$WM/ckpt_latest.pt" ] && R=(--resume "logs/$WM/ckpt_latest.pt")
imagidex-train --run "$WM" --dataset "bench:$LIB" --num-envs 1024 --iterations 40000 --stop-at 24000 --seed "$SEED" "${R[@]}"
imagidex-train-ppo --run "$PPO" --dataset "bench:$LIB" --num-envs 4096 --iterations 6000 --seed "$SEED"
imagidex-bench-curve wm "$WM" --lib "$LIB"
imagidex-bench-curve ppo "$PPO" --lib "$LIB"
imagidex-plot "$LIB"
