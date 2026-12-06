#!/bin/bash
#SBATCH -J ccv
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a100:1
#SBATCH --mem=24G
#SBATCH -t 0-02:00:00
#SBATCH -o logs/ccv_%A_%a.out
#SBATCH -e logs/ccv_%A_%a.err
#SBATCH --export=NONE
#
# Generic array job for the connected-cell Monte Carlo runner.
# Submit from the study root (the folder that contains ccv/ and manifest/), after creating logs/:
#   mkdir -p logs
#   sbatch --array=0-11 sol/ccv_array.sbatch manifest/manifest_v1.json out/production
#   sbatch --array=0-11 sol/ccv_array.sbatch manifest/manifest_v1.json out/scale01 "--scale 0.1"
# Arguments: $1 manifest path (relative to study root), $2 output dir, $3 optional extra runner args.
# Re-submitting the same command resumes: valid shards are skipped by the runner.
# GPU: a full A100 (40 or 80 GB), RC Hardware p3-4. Not -G 1: that may give an A30 or a MIG slice.

# EDIT if the conda/mamba environment on Sol has another name. Environment variables are not
# inherited across --export=NONE, so the name is fixed here inside the script.
CCV_ENV=madiEnv

cd "${SLURM_SUBMIT_DIR}"

module purge
module load mamba/latest
source activate "${CCV_ENV}"

echo "task ${SLURM_ARRAY_TASK_ID} job ${SLURM_JOB_ID} array ${SLURM_ARRAY_JOB_ID}"
echo "which python: $(which python)"
python -c "import sys, numpy; print('python', sys.version.split()[0]); print('numpy', numpy.__version__)"
python -c "import numba; from numba import cuda; print('numba', numba.__version__); print('cuda available', cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
hostname
date

export NUMBA_CACHE_DIR="${SLURM_SUBMIT_DIR}/local_cache/numba_${SLURM_JOB_ID}"

python -m ccv.runner --manifest "$1" --task "${SLURM_ARRAY_TASK_ID}" --out-dir "$2" --device gpu --max-minutes 100 $3
rc=$?
echo "runner exit status: $rc"
date
exit $rc
