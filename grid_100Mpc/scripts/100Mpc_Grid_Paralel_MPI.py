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
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
#########
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
mp = m_p.to(u.g).value
MpcTocm = 3.08567758*10**24
def load_and_sum(temp_file, queue):
    if os.path.exists(temp_file):
        data = np.load(temp_file)
        queue.put(data)
    else:
        print(f"File {temp_file} not found. Skipping.")
def M6(r,r0, h, D):
    import numpy as np
    from numpy import pi, sqrt, exp
    ##########D = dimension#######
    ##########h = smoothing length########
    d = np.sqrt((r-r0)**2)
    q = d/h
    V = [2.0, 2*pi*d, 4*pi*d**2]
    sigma = np.array([1.0/120*3, 7.0/(478.0*np.pi)*3**2, 1.0/(120*np.pi)*3**3])
    if q >= 0 and q < 1.0/3:
        w = (3.0)**5*(1.0 - q)**5 - 6*(3.0)**5*(2.0/3-q)**5+15*(3)**5*(1.0/3-q)**5
    elif q >= 1.0/3 and q < 2.0/3:
        w = (3.0)**5*(1.0 - q)**5 - 6*(3.0)**5*(2.0/3-q)**5
    elif q >= 2.0/3 and q < 1.0:
        w = (3.0)**5*(1.0 - q)**5
    else:
        w = 0
    W =  h**(-D)*sigma[D-1]*w
    return W


def W(qz,qxy,D):
    import numpy as np
    from numpy import pi, sqrt, exp
    ##########D = dimension#######
    ##########h = smoothing length########
    q = np.sqrt(qxy**2 + qz**2)
    sigma = np.array([1.0/120*3, 7.0/(478.0*np.pi)*3**2, 1.0/(120*np.pi)*3**3])
    if q >= 0 and q < 1.0/3:
        w = (3.0)**5*(1.0 - q)**5 - 6*(3.0)**5*(2.0/3-q)**5+15*(3)**5*(1.0/3-q)**5
    elif q >= 1.0/3 and q < 2.0/3:
        w = (3.0)**5*(1.0 - q)**5 - 6*(3.0)**5*(2.0/3-q)**5
    elif q >= 2.0/3 and q < 1.0:
        w = (3.0)**5*(1.0 - q)**5
    else:
        w = 0
    W =  sigma[D-1]*w
    return W

    

def Gauss(r, r0, h, D):
    from numpy import pi, sqrt, exp
    d = sqrt((r-r0)**2)
    V = [2.0, 2*pi*d, 4*pi*d**2]
    sigma = [1/sqrt(pi), 1/pi, 1.0/(pi*sqrt(pi))]
    W = h**(-D)*sigma[D-1]*exp(-(r-r0)**2/h**2)
    W = W*V[D-1]
    return W



def F(qxy):
    from scipy import integrate
    v ,err = integrate.quad(W,  -np.sqrt(1-qxy**2), np.sqrt(1-qxy**2), args = (qxy,3))
    return v
qxy =np.linspace(0, 1, 1000)
Fxy = np.array(list(map(F, qxy)))

def F_xy(q):
    qxy =np.linspace(0, 1, 1000)
    q_xy = bisect.bisect(qxy, q) - 1 
    W = Fxy[q_xy]
    return W
plt.plot(qxy,Fxy)

def handle_boundary_conditions(pos, L):
    """
    处理周期性边界条件
    """
    # 检查每个维度是否超出边界
    for i in range(3):
        idx = pos[:, i] < 0
        pos[idx, i] += L[i]
        idx = pos[:, i] >= L[i]
        pos[idx, i] -= L[i]
    return pos
from scipy.spatial import cKDTree

def find_particles_within_RV(pos, halo_center, RV, Lbox):
    # Apply periodic boundary conditions to halo center
    halo_center = np.mod(halo_center, Lbox)

    # Build KDTree with periodic boundary conditions
    tree = cKDTree(pos, boxsize=Lbox)

    # Find all particles within RV of halo center
    idx = tree.query_ball_point(halo_center, RV)

    # Calculate distances of all particles within RV
    dist = np.sqrt(np.sum((pos[idx] - halo_center)**2, axis=1))

    # Check for particles that cross periodic boundaries
    crossings = pos[idx] - halo_center
    crossings = np.mod(crossings + Lbox/2, Lbox) - Lbox/2
    crossing_dist = np.sqrt(np.sum((crossings)**2, axis=1))
    mask = crossing_dist < dist
    idx = np.array(idx)
    idx[mask] = idx[mask] + len(pos)
    dist[mask] = crossing_dist[mask]

    return idx, dist

from scipy.spatial.transform import Rotation
from math import atan2, degrees
def rotation_matrix(angle, axis):
    """计算绕着某个坐标轴旋转某个角度的旋转矩阵"""
    sina = np.sin(angle)
    cosa = np.cos(angle)
    if axis == 0:
        # 绕X轴旋转
        R = np.array([[1, 0, 0], [0, cosa, -sina], [0, sina, cosa]])
    elif axis == 1:
        # 绕Y轴旋转
        R = np.array([[cosa, 0, -sina], [0, 1, 0], [sina, 0, cosa]])
    elif axis == 2:
        # 绕Z轴旋转
        R = np.array([[cosa, sina, 0], [-sina, cosa, 0], [0, 0, 1]])
    return R

def find_los_through_sphere(Halo_c_pos, los_vec, smooth_len):

    center = Halo_c_pos
    
    # 球面半径为平滑长度
    radius = smooth_len
    
    # 存储穿过球面的LOS的索引
    through_indices = []
    
    # 遍历所有LOS
    for i in range(len(los_vec)):
        # 获取当前LOS的方向向量
        direction_vec = los_vec[i]
        
        # 将方向向量单位化
        direction_vec /= np.linalg.norm(direction_vec)
        
        # 沿着LOS的方向向量延长LOS
        # 延长长度应该取一个足够大的值，比如1e10，以确保延长后的LOS一定会穿过球面
        end_point = direction_vec * 1e10
        
        # 判断当前LOS是否与球面有交点
        center = Halo_c_pos
        center_to_origin = center - [0, 0, 0]
        
        # 计算LOS与球的交点
        a = np.dot(direction_vec, direction_vec)
        b = 2 * np.dot(direction_vec, center_to_origin)
        c = np.dot(center_to_origin, center_to_origin) - radius**2
        
        # 计算判别式
        delta = b**2 - 4*a*c
        
        if delta >= 0:
            # 如果判别式大于等于0，则说明当前LOS穿过了球面
            through_indices.append(i)
            
    return through_indices


import numpy as np
from scipy.integrate import quad
# 宇宙学参数
Omega_m = 0.31  # 物质密度参数
Omega_Lambda = 0.69  # 暗能量密度参数
H_0 = 67.66  # 哈勃常数，单位为 km/s/Mpc
c = 299792.458  # 光速，单位为 km/s

# 计算共动距离和尺度因子的函数
def comoving_distance(z):
    integrand = lambda zp: 1.0 / np.sqrt(Omega_m * (1.0+zp)**3 + Omega_Lambda)
    integral, _ = quad(integrand, 0, z)
    return c/H_0 * integral

def scale_factor(z):
    return 1.0 / (1.0 + z)
# 使用共享内存数组


# Convert shared array to numpy array for easier manipulation
def shared_array_to_numpy(shared_arr, shape):
    return np.frombuffer(shared_arr.get_obj()).reshape(shape)

# Function to initialize the worker
def init_worker(shared_arr_name, shape, lock):
    global grid_density, shared_grid_density_lock
    existing_shm = shared_memory.SharedMemory(name=shared_arr_name)
    grid_density = np.ndarray(shape, dtype=np.float64, buffer=existing_shm.buf)
    shared_grid_density_lock = lock
    
def weighted_density_contribution(pos, h, sphmass, f_e, grid_density, grid_size, Lbox, index, start_time, particle_num):
    """Compute the weighted density contribution of a particle to the grid"""
    grid_min = np.floor((pos - h) / grid_size).astype(int)
    grid_max = np.ceil((pos + h) / grid_size).astype(int)
    sys.stdout.flush()
    for i in range(grid_min[0], grid_max[0] + 1):
        for j in range(grid_min[1], grid_max[1] + 1):
            for k in range(grid_min[2], grid_max[2] + 1):
                grid_center = np.array([i, j, k]) * grid_size + grid_size / 2
                distance = np.linalg.norm(grid_center - pos)
                weight = M6(distance * MpcTocm, 0, h * MpcTocm, 3)
                if weight > 0:
                    #print(f"i,j,k:{i % Lbox, j % Lbox, k % Lbox}")
                    grid_density[int(i % Lbox), int(j % Lbox), int(k % Lbox)] += sphmass * f_e * weight
    if index%100000==0:                
        print(f"Weighted density contribution computed for particle at {pos}")
        now = time.time()
        run_time = now - start_time
        print(f"Program has been running for: {run_time:.2f} seconds")
        estimated_remaining_time = run_time/(index+1)*particle_num / 3600
        print(f"Estimated remaining time: {estimated_remaining_time:.2f} hours")
        sys.stdout.flush()

def weighted_density_contribution(pos, h, sphmass, f_e, grid_size, Lbox):
    grid_min = np.floor((pos - h) / grid_size).astype(int)
    grid_max = np.ceil((pos + h) / grid_size).astype(int)
    MpcTocm = 3.08567758*10**24
    local_grid_density = np.zeros((int(Lbox // grid_size), int(Lbox // grid_size), int(Lbox // grid_size)), dtype=np.float64)
    # 计算网格单元格体积
    cell_volume = grid_size**3 * MpcTocm**3
    total_weight = 0
    weight_contributions = []

    for i in range(grid_min[0], grid_max[0] + 1):
        for j in range(grid_min[1], grid_max[1] + 1):
            for k in range(grid_min[2], grid_max[2] + 1):
                grid_center = np.array([i, j, k]) * grid_size + grid_size / 2
                grid_center = np.mod(grid_center, Lbox)
                distance = np.linalg.norm(np.mod(grid_center - pos + Lbox / 2, Lbox) - Lbox / 2)
                weight = M6(distance * MpcTocm , 0, h * MpcTocm , 3)
                if weight > 0:
                    total_weight += weight
                    weight_contributions.append((i, j, k, weight))

    distributed_mass = 0

    if total_weight == 0:
        nearest_grid = np.round(pos / grid_size).astype(int)
        nearest_grid = np.mod(nearest_grid, Lbox)
        mass_contribution = sphmass * f_e / mp / cell_volume 
        local_grid_density[int(nearest_grid[0] % local_grid_density.shape[0]),
                           int(nearest_grid[1] % local_grid_density.shape[1]),
                           int(nearest_grid[2] % local_grid_density.shape[2])] += mass_contribution
        distributed_mass += mass_contribution
    else:
        for i, j, k, weight in weight_contributions:
            normalized_weight = weight / total_weight
            mass_contribution = sphmass * f_e * normalized_weight / mp / cell_volume 
            local_grid_density[int(i % local_grid_density.shape[0]),
                               int(j % local_grid_density.shape[1]),
                               int(k % local_grid_density.shape[2])] += mass_contribution
            distributed_mass += mass_contribution

    return local_grid_density

def process_particle_chunk(start, end, sphpos, smoothlen, sphmass_cgs, f_e, grid_size, Lbox, temp_file):
    local_grid_density = np.zeros((int(Lbox // grid_size), int(Lbox // grid_size), int(Lbox // grid_size)), dtype=np.float64)
    
    for index in tqdm(range(start, end), desc=f"Processing particles {start} to {end}"):
        local_grid_density += weighted_density_contribution(
            sphpos[index], smoothlen[index], sphmass_cgs[index], f_e[index],
            grid_size, Lbox
        )
    
    np.save(temp_file, local_grid_density)
    print(f"Process {start}-{end} saved temp file {temp_file}")
    sys.stdout.flush()
    return temp_file

def load_and_sum(temp_file, queue):
    grid_density = np.load(temp_file)
    queue.put(grid_density)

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


def calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, grid_density, grid_size, Lbox, n_bins, start_times):
    """Calculate electron number density using the precomputed weighted grid density."""
    pos = LC_shifted[k][i]
    grid_pos = np.floor(pos / grid_size).astype(int)
    ne_LC_shifted_k_i = grid_density[grid_pos[0] % Lbox[0], grid_pos[1] % Lbox[1], grid_pos[2] % Lbox[2]]
    
    if (k * n_bins + i) % 400 == 0:
        print("This is the %d steps" % (k * n_bins + i))
        sys.stdout.flush()
        end_time = time.time()
        run_time = end_time - start_time
        print(f"Program has been running for: {run_time:.2f} seconds")
        estimated_remaining_time = ((Snap_num * LC_num * n_bins / (k * n_bins + i + 1e-30) * run_time - run_time) / 3600)
        print(f"Estimated remaining time: {estimated_remaining_time:.2f} hours")
        sys.stdout.flush()
    
    return ne_LC_shifted_k_i

# 红移范围  
z_arr = np.linspace(0, 2, 101)

# 计算共动距离和尺度因子
dC_arr = np.array([comoving_distance(z) for z in z_arr])
a_arr = np.array([scale_factor(z) for z in z_arr])

# 打印表格
print("z\t a\t        dC (Mpc)")
for i in range(len(z_arr)):
    print("{:.2f}\t{:.6f}\t{:.6f}".format(z_arr[i], a_arr[i], dC_arr[i]))
    # 设置参数

import numpy as np
from scipy.optimize import root_scalar

# 宇宙学参数
Omega_m = 0.31  # 物质密度参数
Omega_Lambda = 0.69  # 暗能量密度参数
H_0 = 67.66  # 哈勃常数，单位为 km/s/Mpc
c = 299792.458  # 光速，单位为 km/s

# 计算共动距离和尺度因子的函数
def comoving_distance(z):
    integrand = lambda zp: 1.0 / np.sqrt(Omega_m * (1.0+zp)**3 + Omega_Lambda)
    integral, _ = quad(integrand, 0, z)
    return c/H_0 * integral

def scale_factor(z):
    return 1.0 / (1.0 + z)

# 已知共动距离，求红移和尺度因子的函数
def find_redshift_and_scale_factor(dC):
    # 定义被求解的方程
    equation = lambda z: comoving_distance(z) - dC

    # 使用root_scalar函数求解方程
    sol = root_scalar(equation, bracket=[0, 10])

    # 检查解是否收敛，如果不收敛则返回None
    if not sol.converged:
        return None, None

    # 返回红移和尺度因子
    z = sol.root
    a = scale_factor(z)
    return z, a





comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
# 获取当前进程的 CPU 绑定信息
cpu_affinity = os.sched_getaffinity(0)
cpu_info = f"Rank {rank} is bound to CPUs: {cpu_affinity}"

# 获取当前进程的内存节点信息（如果系统支持 NUMA）
#try:
#    with open(f"/proc/{os.getpid()}/numa_maps", "r") as f:
#        numa_info = f.read()
#except FileNotFoundError:
#    numa_info = "NUMA information not available."

#print(cpu_info)
#print(numa_info)
# 假设共动距离为5330 Mpc
dC = 5330
work_size = size
# 求解红移和尺度因子
z, a = find_redshift_and_scale_factor(dC)

# 打印结果
if rank == 0:
    if z is None:
        print("无法求解红移和尺度因子。")
    else:
        print("共动距离 dC = {:.2f} Mpc 对应的红移为 z = {:.4f}，尺度因子为 a = {:.4f}".format(dC, z, a))
    ###############################L50
    # sim name, snapshot file, FoF file.
print("Start the data-reading part")
Data_path = "/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/"
#file_N_min = 20
file_N_min = 20
file_N_max = 20
snapfile = []
snapshot_dirs = [name for name in os.listdir(Data_path) if re.match(r'snapdir_\d+', name)]
numbers = [int(re.findall(r'\d+', name)[0]) for name in snapshot_dirs]
numbers.sort(reverse=True)

redshifts = []
prev_redshift = None  # To keep track of the previous redshift

for num in numbers:
    if (num >= file_N_min) & (num<=file_N_max):
        snap_dir = "snapdir_{:03d}".format(num)
        snap_file = "snapshot_{:03d}".format(num)
        full_path = os.path.join(Data_path, snap_dir, snap_file)
        with h5py.File(full_path + ".0.hdf5", "r") as f:
            redshift = f["Header"].attrs["Redshift"]
            if prev_redshift is None or redshift - prev_redshift >= 0.1:
                snapfile.append([full_path])
                redshifts.append(redshift)
                prev_redshift = redshift  # Update the previous redshift

# Print the obtained snapfile and redshifts
if rank == 0:
    for path, redshift in zip(snapfile, redshifts):
        print(redshift, path)
        sys.stdout.flush()

# Find the maximum redshift (zmax)
z_max = max(redshifts)
print(f"z_max: {z_max}")
z_max = 0.05
# set alias name
alias_snap = {
    "rho": "PartType0/Density",
    #"u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates",
#    "dmpos": "PartType1/Coordinates",
#    "starpos": "PartType4/Coordinates",
    "smoothlen": "PartType0/SmoothingLength"
}

alias_frac = {    
#    "n_HI": "PartType0/HI",
#    "n_HII": "PartType0/HII",
    #'n_DI': "PartType0/DI",
    #'n_DII': "PartType0/DII",
    "n_e": "PartType0/ElectronAbundance",
#    "n_HeI": "PartType0/HeI",
#    "n_HeII": "PartType0/HeII",
#    "n_HeIII": "PartType0/HeIII",
    #"n_H2I": "PartType0/H2I",
    #"n_H2II": "PartType0/H2II",
    
 }

alias_T = {
     "T": "PartType0/Temperature"
}  

alias_mass = {
    "sphmass": 0,
    #"dmmass": 1,
    #"starmass": 4
}
alias_fof = {
    "halomass": "Group/GroupMass",
    "halopos": "Group/GroupPos",
    "halonum": "Group/GroupNsubs",
    "halo0": "Group/GroupFirstSub",
    "halolen": "Group/GroupLen",
    "haloRV" : "Group/Group_R_Crit200",
    "haloMV": "Group/Group_M_Crit200"
}


alias_subfind = {
    "subhalopos": "Subhalo//SubhaloPos",
    "subhalomass": "Subhalo/SubhaloMass",
    "subhaloGrNr": "Subhalo/SubhaloGrNr",
    "subhaloparent": "Subhalo/SubhaloParent",
    "subhalolen" : "Subhalo/SubhaloLen"
    
}

a_scaling = {
    "rho": "-3",
    "u": "0",
    "sphpos": "1",
    "dmpos": "1",
    "starpos": "1",
    "smoothlen": "1",
    "T": "0",
    "sphmass": "0",
    "starmass": "0",
    "halopos": "1",
    "halomass": "0",
    "halolen": "0",
    "halonum": "0",
    "halo0": "0",
    "subhalopos": "1",
    "subhalomass": "0",
    #"subhalolen" : "0",
    "haloRV" : "1",
    "haloMV": "0"
    
}

h_scaling = {
    "rho": "2",
    "u": "0",
    "sphpos": "-1",
    "dmpos": "-1",
    "starpos": "-1",
    "smoothlen": "-1",
    "T": "0",
    "sphmass": "-1",
    "starmass": "-1",
    "halopos": "-1",
    "halomass": "-1",
    "halolen": "0",
    "halonum": "0",
    "halo0": "0",
    "subhalopos": "-1",
    "subhalomass": "-1",
    #"subhalolen" : "0",
    "haloRV" : "-1",
    "haloMV": "-1"
}

# radial bin of log(r[Mpc])
#Xbins = np.linspace(-2, 1, num=20)
#Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2
# ----------------------------------------#
# initialization
data = [{} for i in range(len(snapfile))]
for i in range(len(snapfile)):
    for key in alias_snap.keys():
        data[i][key] = np.empty((0, 3))
    for key in alias_mass.keys():
        data[i][key] = np.empty((0, 3))
    for key in alias_frac.keys():
        data[i][key] = np.empty((0, 3))
    #for key in alias_T.keys():
    #    data[i][key] = np.empty((0, 3))
    #for key in alias_fof.keys():
        #data[i][key] = np.empty((0, 3))
    #for key in alias_subfind.keys():
        #data[i][key] = np.empty((0, 3))

scaling = [{} for i in range(len(snapfile))]
#data_sub = 

snapfile_len = len(snapfile)
# 读取当前节点上的CPU数量
cpu_count = psutil.cpu_count()
print(f"Rank: {rank}, Size: {size}, CPU Count: {cpu_count}")
# Ensure that the minimum number of files each rank handles is at least 1.
# Distribute the remainder among the first few ranks.
base_per_rank = snapfile_len // size
remainder = snapfile_len % size

start_idx = rank * base_per_rank
#end_idx = start_idx + base_per_rank + 1
end_idx = start_idx  + 1
if start_idx < snapfile_len:
    print("Rank:", rank, "Start index:", start_idx, "End index:", end_idx)
    sys.stdout.flush()


for i in range(start_idx, end_idx):
    try:
        # 数据读取代码
    #for i in range(len(snapfile)): 
        if rank == 0:    
            print("\nstart reading data of {}...".format(snapfile[i][0]))
            sys.stdout.flush()
        try:
            fname = "{}.hdf5".format(snapfile[i][0])
            f = h5py.File(fname, "r")
        except:
            fname = "{}.0.hdf5".format(snapfile[i][0])
            f = h5py.File(fname, "r")
        # load header
        a = f["Header"].attrs["Time"]
        z0 = f["Header"].attrs["Redshift"]
        try:
            h = f["Header"].attrs["HubbleParam"]
            Omega_0 = f["Header"].attrs["Omega0"]
            OmegaLambda = f["Header"].attrs["OmegaLambda"]
        except:
            h = f["Parameters"].attrs["HubbleParam"]
            Omega_0 = f["Parameters"].attrs["Omega0"]
            OmegaLambda = f["Parameters"].attrs["OmegaLambda"]
        #Omega_b = f["Parameters"].attrs["OmegaBaryon"]

        comoving = 1
        a = comm.bcast(a, root=0)
        z0 = comm.bcast(z0, root=0)
        h = comm.bcast(h, root=0)
        Omega_0 = comm.bcast(Omega_0, root=0)
        OmegaLambda = comm.bcast(OmegaLambda, root=0)

        if comoving == 1:
            if rank == 0: 
                print("This is cosmological run. Scaling code values to physical value.")
                print("a = {}, h = {}".format(a, h))
                sys.stdout.flush()
        else:
            if rank == 0: 
                print("This is non-cosmological run. Setting a = h = 1.")
            sys.stdout.flush()
            a = h = 1
        data[i]["a"] = a
        data[i]["HubbleParam"] = h
        scaling[i]["a"] = a
        scaling[i]["h"] = h
        MassTable = f["Header"].attrs["MassTable"]
        print("Mass table: {}".format(MassTable))
        NumPart_Total = f["Header"].attrs["NumPart_Total"]
        Boxsize = f["Header"].attrs["BoxSize"]
        print("Total number of particles: {}".format(NumPart_Total))
        sys.stdout.flush()
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
        SPHlengthtocm = f['Parameters'].attrs["UnitLength_in_cm"]
        #SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
        SPHmasstocgs = f['Parameters'].attrs["UnitMass_in_g"]
        SPHdensitytocgs = SPHmasstocgs/SPHlengthtocm**3
        Boxsize = comm.bcast(Boxsize, root=0)
        nfile = comm.bcast(nfile, root=0)
        SPHdensitytocgs = comm.bcast(SPHdensitytocgs, root=0)
        SPHmasstocgs = comm.bcast(SPHmasstocgs, root=0)
        f.close()
        sys.stdout.flush()
        # load particle data
        for j in range(nfile):
            if nfile == 1:
                fname = "{}.hdf5".format(snapfile[i][0])
            else:
                fname = "{}.{}.hdf5".format(snapfile[i][0], j)
            f = h5py.File(fname, "r")
            #d[i] = f
            NumPart_ThisFile = f["Header"].attrs["NumPart_ThisFile"]
            print("\nreading {}th file.".format(j))
            print("Number of particles in this file: {}".format(NumPart_ThisFile))
            sys.stdout.flush()
            for key in alias_snap.keys():
                try:
                    print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_snap[key]].attrs["a_scaling"], f[alias_snap[key]].attrs["h_scaling"]))
                    sys.stdout.flush()
                except: 
                    print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
                    sys.stdout.flush()
                sys.stdout.flush()
                try:
                    array = np.array(f[alias_snap[key]])
                except:
                    continue
                try:
                    array *= a**f[alias_snap[key]].attrs["a_scaling"]
                    array *= h**f[alias_snap[key]].attrs["h_scaling"]
                except:
                    if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
                        array = array
                    else:
                        array *= a**int(a_scaling[key])
                        array *= h**int(h_scaling[key])
                if len(np.shape(array)) == 1:
                    # scalar value
                    data[i][key] = np.append(data[i][key], array)
                else:
                    # vector value
                    data[i][key] = np.vstack((data[i][key], array))
                    print("loading {}".format(key))
                sys.stdout.flush()
                del array
            for key in alias_frac.keys():
                array = np.array(f[alias_frac[key]])
                if len(np.shape(array)) == 1:
                    array = np.array(f[alias_frac[key]])
                    # scalar value
                    data[i][key] = np.append(data[i][key], array)
                else:
                    # vector value
                    array = np.array(f[alias_frac[key]])
                    data[i][key] = np.vstack((data[i][key], array))
                del array
            #for key in alias_T.keys():
            #    print("loading {}.\n\tmultipling by a^0 h^-0 to get physical value".format(key))
                    # load particle mass from particle data
            #    sys.stdout.flush()
            #    array = np.array(f["{}".format(alias_T[key])])
            #    data[i][key] = np.append(data[i][key], array)
            #    del array
            for key in alias_mass.keys():
                print(
                    "loading {}.\n\tmultipling by a^0 h^-1 to get physical value".format(key))
                sys.stdout.flush()
                if MassTable[alias_mass[key]] == 0:
                    # load particle mass from particle data
                    array = np.array(f["PartType{}/Masses".format(alias_mass[key])])
                    array *= h**-1
                    data[i][key] = np.append(data[i][key], array)
                else:
                    array = np.full(
                        NumPart_ThisFile[alias_mass[key]], MassTable[alias_mass[key]])
                    data[i][key] = np.append(data[i][key], array)
                del array
            f.close()
    except Exception as e:
        print(f"Error in rank {rank}: {e}")
        sys.stdout.flush()
        comm.Abort()
comm.Barrier()
print("Finish the data-reading part")




Snap_num = len(snapfile)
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
n_bins = 500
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
Bin_num = 500
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

num_cores = multiprocessing.cpu_count()
num_cores = 30
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Load your data here and set up variables...

for ii in range(Snap_num):
    ne_LC_shifted = np.zeros([LC_num, n_bins])
    ne_LC_Ion_shifted = np.zeros([LC_num, n_bins])
    DM_IGM_LC = np.zeros([LC_num, DM_IGM_num]) 
    Lbox = Boxsize
    L = Lbox
    print(f"Start the DM calucalte part of {snapfile[ii][0]}")
    sys.stdout.flush()
    sphX_bins = np.linspace(0, Boxsize, Bin_num)
    sphY_bins = np.linspace(0, Boxsize, Bin_num)
    sphZ_bins = np.linspace(0, Boxsize, Bin_num)
    sphpos = data[ii]["sphpos"] * h / a
    Smoothlen = data[ii]['smoothlen'] * h / a
    bin_size = Boxsize / Bin_num
    dx = sphX_bins[1] - sphX_bins[0]
    dy = sphY_bins[1] - sphY_bins[0]
    dz = sphZ_bins[1] - sphZ_bins[0]
    diag = np.sqrt(2)/2*dx
    for i in range(len(Smoothlen)):
        Smoothlen[i] = max(Smoothlen[i], diag)
    SPHmass_o = data[ii]["sphmass"]
    SPHmass_cgs = SPHmass_o * SPHmasstocgs
    f_e = data[ii]['n_e']
    z_low = redshifts[ii]
    Lbox = int(Boxsize)
    grid_size = 0.2
    grid_shape = int(Lbox // grid_size)
    particle_num = len(sphpos)
    grid_shape_tuple = (grid_shape, grid_shape, grid_shape)
    grid_density = np.zeros(grid_shape_tuple, dtype=np.float64)
    
    #num_cores = multiprocessing.cpu_count()
    chunk_size = particle_num // size
    temp_file = f'/sqfs/home/z6b340/code/temp_file/temp_grid_density_{rank}.npy'

    start = rank * chunk_size
    end = (rank + 1) * chunk_size if rank != size - 1 else particle_num

    process_particle_chunk(start, end, sphpos, Smoothlen, SPHmass_cgs, f_e, grid_size, Lbox, temp_file)

    comm.Barrier()

    if rank == 0:
        total_grid_density = np.zeros(grid_shape_tuple, dtype=np.float64)
        print(f"Start Sum-up:")

        for i in range(size):
            temp_file = f'/sqfs/home/z6b340/code/temp_file/temp_grid_density_{i}.npy'
            if os.path.exists(temp_file):
                try:
                    # 读取并合并临时文件的数据
                    temp_data = np.load(temp_file)
                    total_grid_density += temp_data
                    print(f"File {temp_file} merged successfully.")
                except Exception as e:
                    print(f"Error loading {temp_file}: {str(e)}")
            else:
                print(f"File {temp_file} does not exist. Skipping.")

        print(f"max_grid_density: {np.max(total_grid_density)}")

        output_file = directory_path + f'grid_density_parallel_{ii}.h5'
        with h5py.File(output_file, 'w') as f:
            f.create_dataset('grid_density', data=total_grid_density)
            f.attrs['grid_shape'] = grid_shape_tuple
            f.attrs['grid_size'] = grid_size
            f.attrs['Lbox'] = Lbox

        print(f"Grid density data saved to {output_file}")

        #for i in range(size):
        #    temp_file = f'/sqfs/home/z6b340/code/temp_file/temp_grid_density_{i}.npy'
        #    if os.path.exists(temp_file):
        #        os.remove(temp_file)
        #        print(f"Temp file {temp_file} removed.")
