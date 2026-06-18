#!/bin/bash
#PBS -N IGM_type_z_P_20
#PBS --group=hp240141
#PBS -q SQUID
#PBS -l elapstim_req=15:00:00,cpunum_job=60,memsz_job=248GB
#PBS -b 2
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

#mpirun ${NQSV_MPIOPTS} -genv I_MPI_DEBUG 5 -np 2 -genv I_MPI_PIN_DOMAIN=node  python3 $PBS_O_WORKDIR/f_igm_z_halo_paralell_MPI_type.py 1 0.0 > logfile_figm_z_P_type1
#wait

#mpirun ${NQSV_MPIOPTS} -genv I_MPI_DEBUG 5 -np 2 -genv I_MPI_PIN_DOMAIN=node  python3 $PBS_O_WORKDIR/f_igm_z_halo_paralell_MPI_type.py 2 0.0 > logfile_figm_z_P_type
#wait

mpirun ${NQSV_MPIOPTS} -genv I_MPI_DEBUG 5 -np 2 -genv I_MPI_PIN_DOMAIN=node  python3 $PBS_O_WORKDIR/f_igm_z_halo_paralell_MPI_type.py 3 0.0
