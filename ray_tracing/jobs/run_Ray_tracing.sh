#!/bin/bash
#PBS -N Ray_tracing
#PBS --group=hp240141
#PBS -q SQUID
#PBS -l elapstim_req=14:00:00,cpunum_job=60,memsz_job=248GB
#PBS -b 1
#PBS -T intmpi
#PBS -v OMP_NUM_THREADS=60
#PBS -M zzhang@astro-osaka.jp
#PBS -mabe
cd $PBS_O_WORKDIR
source ~/.bashrc
conda activate zhangzhao-env
#module load BaseGCC
#module load BaseCPU
#module load BasePy

mpirun ${NQSV_MPIOPTS} \
  -genv I_MPI_DEBUG 5 \
  -np 1 \
  -genv I_MPI_PIN_DOMAIN=node \
  python3 -u Ray_tracing_Chime_window_no_rotating.py \
  --base-dir /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output \
  --agn-tag f \
  --level 9 \
  --snap-min 12 \
  --snap-max 20 \
  --nlos 100000 \
  --z-max 2.21 \
  --n-z-out 1000 \
  --overlap-bins 16 \
  --verbose \
  --output-dir /sqfs/work/hp240141/z6b340/results \
  > dmcone_Fiducial_CHIME_z2p21_nlos100k.out 2>&1 