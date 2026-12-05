#!/bin/bash
#SBATCH --job-name=neuropil_pilot
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-02:30:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -G a30:1
#SBATCH --mem=24G
#SBATCH --array=0-15
#SBATCH -o logs/neuropil_pilot_%A_%a.out
#SBATCH -e logs/neuropil_pilot_%A_%a.err
#SBATCH --export=NONE

# Neuropil waveform pilot, Stage 1 on Sol: one GPU task per shard (task k runs shard k of 16).
#
# Submit from the repository root on Sol, /scratch/<asurite>/madi/Custom_MADI:
#   mkdir -p logs            (Slurm does not create the -o / -e directory)
#   sbatch analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch
#       full run, 16 tasks, writes data/shards_v2/ (output_version 2)
#   sbatch -q debug -t 0-00:15:00 --array=0-0 ... smoke
#       task-0 smoke test: 2 points x 16 x 6250 walkers (fills an A30) + a small x3d pair,
#       1 replicate and 1 kappa-stencil point; writes data/smoke_v2/ and prints Msteps/s for the walltime projection
#   sbatch analysis/neuropil_waveform_pilot/sol/run_neuropil_pilot.sbatch c2real
#       the same 1088 points on the real Connectome 2.0 shells (delta 6, Delta 13/30, 500 mT/m;
#       sim/encodings_c2real/, built by realdata/build_c2_encodings.py); writes data/shards_c2real/
#
# Mode is a positional argument (full, c2real or smoke); the default is full.  Any other
# value exits 2.
#
# Command-line overrides replace the #SBATCH values above:
#   -G a100:1                 A100 instead of A30
#   -G a100:1 -C a100_80      A100 80 GB
#   -p general -q public      only if one task needs more than 4 hours
# Never request mi200, arm, or Grace Hopper nodes: this code runs on NVIDIA CUDA.

# Sol's documented activation pattern; keep it exactly as written.
module load mamba/latest
source activate madiEnv

PYTHON_BIN="$(command -v python)"
echo "python: ${PYTHON_BIN}"
if [[ "${PYTHON_BIN}" != */madiEnv/bin/python ]]; then
  echo "ERROR: source activate madiEnv did not select madiEnv's Python; aborting." >&2
  exit 2
fi

if [[ -z "${SLURM_SUBMIT_DIR:-}" || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: submit this file with sbatch as an array job; SLURM variables are missing." >&2
  exit 2
fi
cd "${SLURM_SUBMIT_DIR}" || exit 2
mkdir -p logs analysis/neuropil_waveform_pilot/data/shards_v2 analysis/neuropil_waveform_pilot/data/smoke_v2   analysis/neuropil_waveform_pilot/data/shards_c2real

echo "job: ${SLURM_JOB_ID:-unset}  task: ${SLURM_ARRAY_TASK_ID}"
echo "host: $(hostname)"
echo "git: $(git rev-parse HEAD 2>/dev/null || echo unavailable)"
nvidia-smi || echo "WARNING: nvidia-smi failed"

MODE="${1:-full}"
case "${MODE}" in
  full)
    "${PYTHON_BIN}" -m analysis.neuropil_waveform_pilot.sim.run_shard \
      --shard "${SLURM_ARRAY_TASK_ID}" --n-shards 16 \
      --out-dir analysis/neuropil_waveform_pilot/data/shards_v2 --device gpu
    ;;
  c2real)
    "${PYTHON_BIN}" -m analysis.neuropil_waveform_pilot.sim.run_shard       --shard "${SLURM_ARRAY_TASK_ID}" --n-shards 16       --encodings analysis/neuropil_waveform_pilot/sim/encodings_c2real/encodings.npz       --out-dir analysis/neuropil_waveform_pilot/data/shards_c2real --device gpu
    ;;
  smoke)
    "${PYTHON_BIN}" -m analysis.neuropil_waveform_pilot.sim.run_shard \
      --shard "${SLURM_ARRAY_TASK_ID}" --n-shards 16 \
      --points-limit 2 --n-walkers 6250 --x3d-n-walkers 1000 --n-rep 1 --n-stencil 1 \
      --out-dir analysis/neuropil_waveform_pilot/data/smoke_v2 --device gpu
    ;;
  *)
    echo "ERROR: unknown mode '${MODE}'; expected full, c2real or smoke." >&2
    exit 2
    ;;
esac
STATUS=$?
echo "run_shard exit status: ${STATUS}"
exit "${STATUS}"
