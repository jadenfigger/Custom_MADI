#!/bin/bash
#SBATCH -J ccv_check
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00
#SBATCH -o logs/ccv_check_%j.out
#SBATCH -e logs/ccv_check_%j.err
#SBATCH --export=NONE
#
# CPU-only: strict merge of a PREFLIGHT or PILOT shard directory, then the pass/fail checks (lead-owned).
# Submit from the study root:
#   sbatch sol/ccv_check.sbatch manifest/manifest_preflight.json out/preflight out/preflight_merged.npz out/preflight_qc.json
#   sbatch sol/ccv_check.sbatch manifest/manifest_pilot.json     out/pilot     out/pilot_merged.npz     out/pilot_qc.json
# Arguments: $1 manifest, $2 shard dir, $3 merged npz, $4 QC json. Result: last line of the .out log is
# "ALL PASS" or "SOME CHECKS FAILED".

# EDIT if the conda/mamba environment on Sol has another name (not inherited, so fixed here).
CCV_ENV=madiEnv

cd "${SLURM_SUBMIT_DIR}"

module purge
module load mamba/latest
source activate "${CCV_ENV}"

echo "job ${SLURM_JOB_ID}"
hostname
date
python -m ccv.merge --manifest "$1" --shard-dir "$2" --out "$3" --qc "$4"
rc=$?
echo "merge exit status: $rc"
if [ "$rc" -ne 0 ]; then
  echo "SOME CHECKS FAILED"
  exit $rc
fi
python -m ccv.preflight_check --merged "$3" --qc "$4" --production-manifest manifest/manifest_v1.json
rc=$?
echo "check exit status: $rc"
date
exit $rc
