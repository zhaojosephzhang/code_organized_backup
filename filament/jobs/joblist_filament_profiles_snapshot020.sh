python3 /sqfs/home/z6b340/code/filament_profiles_MPI_crocodile.py \
  --base-path /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output \
  --snapshot snapdir_020/snapshot_020 \
  --filament-catalogue /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/Filaments_data/crocodile_galaxies_Mmin1e9.ascii.NDnet.SD.NDnet_s4.up.NDskl.S001.a.NDskl.npy \
  --outdir /sqfs/work/hp240141/z6b340/results/filament_profiles/Fiducial_v1/snapshot_020 \
  --box-size 100 --r-min 0.05 --r-max 30 --n-rbins 40 --length-split 9 20

python3 /sqfs/home/z6b340/code/filament_profiles_MPI_crocodile.py \
  --base-path /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v2/output \
  --snapshot snapdir_020/snapshot_020 \
  --filament-catalogue /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/Filaments_data/crocodile_galaxies_Mmin1e9.ascii.NDnet.SD.NDnet_s4.up.NDskl.S001.a.NDskl.npy \
  --outdir /sqfs/work/hp240141/z6b340/results/filament_profiles/Fiducial_v2/snapshot_020 \
  --box-size 100 --r-min 0.05 --r-max 30 --n-rbins 40 --length-split 9 20

python3 /sqfs/home/z6b340/code/filament_profiles_MPI_crocodile.py \
  --base-path /sqfs/work/hp240141/z6b340/Data/L100N1024_NoBH/output \
  --snapshot snapdir_020/snapshot_020 \
  --filament-catalogue /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/Filaments_data/crocodile_galaxies_Mmin1e9.ascii.NDnet.SD.NDnet_s4.up.NDskl.S001.a.NDskl.npy \
  --outdir /sqfs/work/hp240141/z6b340/results/filament_profiles/NoBH/snapshot_020 \
  --box-size 100 --r-min 0.05 --r-max 30 --n-rbins 40 --length-split 9 20
