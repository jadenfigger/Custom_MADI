#!/bin/bash
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-03:00:00
#SBATCH --mem=4G
#SBATCH -o slurm.%A_%a.out
#SBATCH -e slurm.%A_%a.err
#SBATCH --export=NONE
set -e
module purge
module load mamba/latest
source activate madi_b_614102
export PYTHONNOUSERSITE=1
module list
set -u
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
case "$1" in
    shards)
        key=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "sol/shards.txt")
        test -n "$key"
        idx=$((10#${key#T}))
        python sol/control.py task shards "$key"
        mkdir -p raw/sol_prod/shards
        lock="raw/sol_prod/shards/shard_${key}.lock"
        echo "${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}" > "$lock"
        python cli.py run --run-id sol_prod --truth-index "$idx"
        rm -f "$lock"
        ;;
    seal-shards)
        python sol/control.py seal-shards
        ;;
    *) exit 2 ;;
esac
