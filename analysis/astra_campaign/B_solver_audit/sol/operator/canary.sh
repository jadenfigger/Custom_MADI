#!/bin/bash
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -p htc
#SBATCH -q debug
#SBATCH -t 0-00:15:00
#SBATCH --mem=4G
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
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
python operator/ops.py preflight
python sol/control.py canary-run
python sol/control.py canary
