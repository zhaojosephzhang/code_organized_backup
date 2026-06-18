#!/bin/bash
#PBS -q SQUID
#PBS -N halo_dm_pipeline
#PBS --group=hp240141
#PBS -l elapstim_req=24:00:00
#PBS -b 5
#PBS -T intmpi
#PBS -v OMP_NUM_THREADS=56

cd "$PBS_O_WORKDIR" || exit 1

source ~/.bashrc
conda activate zhangzhao-env

# run_halo_dm_pipeline.py requires a step argument:
#   all, prepare, density_profile, dm_impact, map1d, or map2d
STEP="${STEP:-prepare}"
CONFIG="${CONFIG:-config.yaml}"
LOGFILE="halo_dm_pipeline_${STEP}.txt"

echo "[job] started at $(date)"
echo "[job] working directory: $PWD"
echo "[job] step: $STEP"
echo "[job] config: $CONFIG"

python3 run_halo_dm_pipeline.py "$STEP" --config "$CONFIG" > "$LOGFILE" 2>&1
status=$?

echo "[job] finished at $(date)"
echo "[job] exit status: $status"

exit "$status"
