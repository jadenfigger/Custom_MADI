#!/bin/bash
# FastSurfer 2.5.2 (segmentation on the GPU + surface reconstruction) for sub-002, run inside WSL2 Ubuntu 24.04.
# Runs in the Linux file system (~/fastsurfer_subjects) because FreeSurfer writes symlinks and many small files,
# then copies the subject (symlinks dereferenced) to data/subjects/cdmd/derivatives/fastsurfer/sub-002.
#   bash analysis/cdmd_cohort/abstract/freesurfer/run_fastsurfer.sh      (from the repo root, inside WSL)
set -eo pipefail   # no -u: SetUpFreeSurfer.sh reads unset variables
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
SUB=sub-002
T1=$REPO/data/subjects/cdmd/$SUB/ses-01/anat/${SUB}_ses-01_T1w.nii.gz
SD=$HOME/fastsurfer_subjects
DEST=$REPO/data/subjects/cdmd/derivatives/fastsurfer

export FREESURFER_HOME=$HOME/fs741/usr/local/freesurfer/7.4.1   # FreeSurfer 7.4.1, the version FastSurfer 2.5.2 targets
export FS_LICENSE=$HOME/fs_license.txt
set +e; source "$FREESURFER_HOME/SetUpFreeSurfer.sh" >/dev/null; set -e   # the setup script returns non-zero
export PATH=$HOME/fastsurfer_env/bin:$PATH   # conda-forge Python 3.12 env with FastSurfer's requirements.txt
mkdir -p "$SD"

time "$HOME/FastSurfer/run_fastsurfer.sh" \
    --t1 "$T1" --sid "$SUB" --sd "$SD" \
    --fs_license "$FS_LICENSE" \
    --device cuda --viewagg_device cpu \
    --threads 8 \
    --3T

mkdir -p "$DEST/$SUB"
cp -rL "$SD/$SUB/." "$DEST/$SUB/"
echo "copied to $DEST/$SUB"
