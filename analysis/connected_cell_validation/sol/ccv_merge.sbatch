#!/bin/bash
#SBATCH -J ccv_merge
#SBATCH -p htc
#SBATCH -q public
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00
#SBATCH -o logs/ccv_merge_%j.out
#SBATCH -e logs/ccv_merge_%j.err
#SBATCH --export=NONE
#
# CPU-only strict merge of all shards of one manifest.
# Submit from the study root after creating logs/:
#   sbatch sol/ccv_merge.sbatch manifest/manifest_v1.json out/production out/merged_v1.npz out/merged_v1_qc.json
# Arguments: $1 manifest, $2 shard dir, $3 merged output npz, $4 QC json.
# Add --allow-incomplete only for a deliberately partial merge (the output is then marked complete: false).

# EDIT if the conda/mamba environment on Sol has another name (not inherited, so fixed here).
CCV_ENV=madiEnv

cd "${SLURM_SUBMIT_DIR}"

module purge
module load mamba/latest
source activate "${CCV_ENV}"

echo "job ${SLURM_JOB_ID}"
echo "which python: $(which python)"
hostname
date

python -m ccv.merge --manifest "$1" --shard-dir "$2" --out "$3" --qc "$4"
rc=$?
echo "merge exit status: $rc"
date
exit $rc
