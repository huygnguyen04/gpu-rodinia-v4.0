#!/bin/bash
#SBATCH --job-name=rodinia
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log
#
# Run profile.sh as a SLURM job. Submit it from the repository root, with the
# same arguments as profile.sh. Pass cluster options to sbatch, for example:
#
#   sbatch -p gpu --constraint=h100 profiling/slurm.sh kmeans both
#   sbatch -p gpu --export=ALL,K=64,RUNS=3 profiling/slurm.sh kmeans 4.0 /path/to/data.txt
#
# If nsys and ncu come from a module, load it before you submit.

cd "$SLURM_SUBMIT_DIR" || exit 1
bash profiling/profile.sh "$@"
