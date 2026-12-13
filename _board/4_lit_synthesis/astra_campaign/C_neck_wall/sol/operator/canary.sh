#!/bin/bash
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -p general
#SBATCH -q debug
#SBATCH -t 0-00:15:00
#SBATCH --mem=8G
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --export=NONE
set -e
module purge
module load mamba/latest
source activate madi_c_614103
export PYTHONNOUSERSITE=1
module list
set -u
python operator/ops.py preflight
python study.py canary logs/gate01
python sol/control.py canary
