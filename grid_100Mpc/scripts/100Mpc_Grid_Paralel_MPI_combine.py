from cProfile import label
import numpy as np
import h5py
import matplotlib.pyplot as plt
import astropy
from astropy.io import ascii
import astropy.units as u
from matplotlib import units
from numpy import histogram2d
import matplotlib.colors as colors
import bisect
import math
from math import atan
import time
import warnings
import sys
import os
from numpy import array, sqrt, sin, cos, tan
from mpl_toolkits.mplot3d import Axes3D
import random
import copy
import re
from astropy.cosmology import  Planck18 as cosmo
H0 = cosmo.H0
from astropy.constants import G, c, m_e, m_p
from joblib import Parallel, delayed
from mpi4py import MPI
import multiprocessing
from multiprocessing import Array, Pool
from tqdm import tqdm
import psutil
#print(H_mass_frac, He_mass_frac)
f_IGM =  0.65
directory_path = "/sqfs/work/hp230089/z6b340/results/"
warnings.simplefilter('always', RuntimeWarning)
#########
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
mp = m_p.to(u.g).value

def wait_for_files(temp_files, retry_interval=100):
    """
    等待所有临时文件生成。如果所有文件都存在，返回 True。否则，将一直等待。
    """
    while True:
        missing_files = [f for f in temp_files if not os.path.exists(f)]
        if not missing_files:
            print("All files are generated. Proceeding to merge...")
            return True
        print(f"Waiting for {len(missing_files)} files to be created...")
        time.sleep(retry_interval)  # 每隔 retry_interval 秒检查一次

def retry_load_file(file_path, retries=5, delay=10):
    """
    尝试多次加载文件，如果成功则返回文件数据，否则返回 None。
    """
    for attempt in range(retries):
        try:
            if os.path.exists(file_path):
                return np.load(file_path)
        except Exception as e:
            print(f"Attempt {attempt + 1}/{retries} failed to load {file_path}: {str(e)}")
        time.sleep(delay)  # 等待一段时间后再次尝试
    return None

def merge_files(temp_files, grid_shape_tuple, max_retries=5):
    """
    合并所有临时文件到总的 grid_density 中。
    如果某些文件缺失，将记录并尝试多次加载。如果最终仍无法加载，将报告缺失文件。
    """
    total_grid_density = np.zeros(grid_shape_tuple, dtype=np.float64)
    merged_files = 0
    missing_files = []

    print(f"Starting to merge {len(temp_files)} files...")

    # 确保所有文件都已经生成
    wait_for_files(temp_files)

    # 合并文件
    for idx, temp_file in enumerate(temp_files):
        temp_data = retry_load_file(temp_file, retries=max_retries)
        if temp_data is not None:
            total_grid_density += temp_data
            merged_files += 1
            print(f"Merging file {idx + 1}/{len(temp_files)}: {temp_file} merged successfully.")
        else:
            print(f"File {temp_file} could not be loaded after {max_retries} retries. Skipping.")
            missing_files.append(temp_file)

    if missing_files:
        print(f"Warning: The following files could not be merged and were skipped: {missing_files}")

    print(f"All available files merged successfully. Total files merged: {merged_files}/{len(temp_files)}.")

    return total_grid_density




Snap_num = 1
MpcTocm = 3.08567758*10**24

print("Start the DM_IGM calucalte part")
sys.stdout.flush()
#The shifted coordinates when light cone passes through 1 BOX
X_Bound_shift = 0
Y_Bound_shift = 0
Z_Bound_shift = 0
X_num = 2
Y_num = 2
LC_num = 4
n_bins = 100
z_temp_tot = []
z_list_tot =  []
a_list_tot = []
dz_tot = []
DM_IGM_num = n_bins
DM_IGM_num = n_bins
ne_LC_shifted_tot = []
ne_LC_Ion_shifted_tot = []
DM_IGM_LC_tot = []
Bin_centers_shifted_tot = []
Distacne = []
start_time = time.time() 
z_temp = 0 
LC_length_total = 0
index_z = 0
overlap_range = 5
#z_max = 0.216
Bin_num = 100
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

num_cores = multiprocessing.cpu_count()
num_cores = 5


# Load your data here and set up variables...

for ii in range(Snap_num):
    Boxsize = 100
    Lbox = 100
    L = Lbox
    sys.stdout.flush()
    sphX_bins = np.linspace(0, Boxsize, Bin_num)
    sphY_bins = np.linspace(0, Boxsize, Bin_num)
    sphZ_bins = np.linspace(0, Boxsize, Bin_num)
    bin_size = Boxsize / Bin_num
    dx = sphX_bins[1] - sphX_bins[0]
    dy = sphY_bins[1] - sphY_bins[0]
    dz = sphZ_bins[1] - sphZ_bins[0]
    diag = np.sqrt(2)/2*dx
    Lbox = int(Boxsize)
    grid_size = 1
    grid_shape = int(Lbox // grid_size)
    grid_shape_tuple = (grid_shape, grid_shape, grid_shape)
    grid_density = np.zeros(grid_shape_tuple, dtype=np.float64)
    

    temp_files = [f'/sqfs/home/z6b340/code/temp_file/temp_grid_density_{i}.npy' for i in range(size)]
    total_grid_density = merge_files(temp_files, grid_shape_tuple)

    print(f"max_grid_density: {np.max(total_grid_density)}")

    output_file = directory_path + f'grid_density_parallel_{ii}.h5'
    with h5py.File(output_file, 'w') as f:
        f.create_dataset('grid_density', data=total_grid_density)
        f.attrs['grid_shape'] = grid_shape_tuple
        f.attrs['grid_size'] = grid_size
        f.attrs['Lbox'] = Lbox

    print(f"Grid density data saved to {output_file}")

    # 清理临时文件
    for temp_file in temp_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    for i in range(size):
        temp_file = f'/sqfs/home/z6b340/code/temp_file/temp_grid_density_{i}.npy'
        if os.path.exists(temp_file):
            os.remove(temp_file)