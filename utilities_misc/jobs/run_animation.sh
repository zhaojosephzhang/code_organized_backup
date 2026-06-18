#!/bin/bash
#PBS -N Animation
#PBS --group=hp240141
#PBS -q SQUID
#PBS -l elapstim_req=24:00:00,cpunum_job=60,memsz_job=248GB
#PBS -b 1
#PBS -T intmpi
#PBS -M zzhang@astro-osaka.jp
#PBS -mabe
cd $PBS_O_WORKDIR
source ~/.bashrc
conda activate zhangzhao-env
# Use all available CPU cores for each MPI process
#export OMP_NUM_THREADS=$(nproc)
#mpirun ${NQSV_MPIOPTS} -genv I_MPI_DEBUG 5 -np 5 -genv I_MPI_PIN_DOMAIN=node  python3 Projection_animation.py > log_animation 2>&1 &

mpirun ${NQSV_MPIOPTS} -genv I_MPI_DEBUG 5 -np 1 -genv I_MPI_PIN_DOMAIN=node  python3 Projection_animation_noparalell.py > log_animation_no 2>&1 &