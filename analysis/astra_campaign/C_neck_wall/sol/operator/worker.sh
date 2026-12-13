#!/bin/bash
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-04:00:00
#SBATCH --mem=8G
#SBATCH -o slurm.%A_%a.out
#SBATCH -e slurm.%A_%a.err
#SBATCH --export=NONE
set -e
module purge
module load mamba/latest
source activate madi_c_614103
export PYTHONNOUSERSITE=1
module list
set -u
case "$1" in
    signals|calibration|inference)
        key=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "sol/$1.txt")
        test -n "$key"
        python sol/control.py task "$1" "$key"
        python study.py run logs/gate01 "$key"
        ;;
    seal-signals|seal-calibration|seal-inference)
        python sol/control.py "$1"
        ;;
    *) exit 2 ;;
esac
