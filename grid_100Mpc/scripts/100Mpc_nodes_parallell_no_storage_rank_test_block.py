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
import pickle
from astropy.cosmology import Planck18 as cosmo
H0 = cosmo.H0
from astropy.constants import G, c, m_e, m_p
from mpi4py import MPI
import subprocess
import gc
from scipy.integrate import quad
from scipy.optimize import root_scalar
import multiprocessing
import threading
import sys
import psutil
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from scipy.optimize import root_scalar
import numpy as np
from scipy.integrate import quad
from joblib import Parallel, delayed, Memory
import multiprocessing
from filelock import FileLock   
import logging
print("CPU_num", cpu_count())
sys.stdout.flush()
print("import succeed")
sys.stdout.flush()
# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DEBUG_MODE = False
#print(H_mass_frac, He_mass_frac)
f_IGM =  0.65
temporary_path = "/sqfs/work/hp230089/z6b340/results/temporary_box_connection"
if os.path.exists(temporary_path) != 1:
    os.mkdir(temporary_path)
    print(f"Directory {temporary_path} created.")
    sys.stdout.flush()
else:
    print(f"Directory {temporary_path} already exists.")
    sys.stdout.flush()
warnings.simplefilter('always', RuntimeWarning)
#########
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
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


def save_to_memmap(data, scaling, ii):
    os.makedirs(temporary_path, exist_ok=True)
    
    # 保存所需的每一个数据项到 memmap，首先检查是否为空
    if data[ii]["sphpos"].size > 0:
        sphpos_memmap = np.memmap(os.path.join(temporary_path, f"sphpos_{ii}.dat"), dtype='float64', mode='w+', shape=data[ii]["sphpos"].shape)
        sphpos_memmap[:] = data[ii]["sphpos"] / scaling[ii]["a"]
        del sphpos_memmap  # 确保释放内存

    if data[ii]['smoothlen'].size > 0:
        smoothlen_memmap = np.memmap(os.path.join(temporary_path, f"smoothlen_{ii}.dat"), dtype='float64', mode='w+', shape=data[ii]['smoothlen'].shape)
        smoothlen_memmap[:] = data[ii]["smoothlen"] / scaling[ii]["a"]
        del smoothlen_memmap

    if data[ii]["sphmass"].size > 0:
        sphmass_memmap = np.memmap(os.path.join(temporary_path, f"sphmass_{ii}.dat"), dtype='float64', mode='w+', shape=data[ii]["sphmass"].shape)
        sphmass_memmap[:] = data[ii]["sphmass"]
        del sphmass_memmap

    if data[ii]["rho"].size > 0:
        rho_memmap = np.memmap(os.path.join(temporary_path, f"rho_{ii}.dat"), dtype='float64', mode='w+', shape=data[ii]["rho"].shape)
        rho_memmap[:] = data[ii]["rho"] * scaling[ii]["a"]**-3
        del rho_memmap

    if data[ii]["n_e"].size > 0:
        ne_memmap = np.memmap(os.path.join(temporary_path, f"n_e_{ii}.dat"), dtype='float64', mode='w+', shape=data[ii]["n_e"].shape)
        ne_memmap[:] = data[ii]["n_e"]
        del ne_memmap

    print(f"Saved memmap files for snapshot {ii}.")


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


def get_mpi_datatype(np_dtype):
    if np_dtype == np.float64:
        return MPI.DOUBLE
    elif np_dtype == np.float32:
        return MPI.FLOAT
    elif np_dtype == np.int32:
        return MPI.INT
    # ... 你可以为其他数据类型继续添加其他条件 ...
    else:
        raise ValueError(f"Unsupported data type: {np_dtype}")

def get_free_memory():
    try:
        # 调用 free -m 命令，单位为MB
        output = subprocess.check_output(['free', '-m']).decode('utf-8').split('\n')
        # 分析输出，获取可用内存
        memory_info = output[1].split()
        total_memory = int(memory_info[1])
        used_memory = int(memory_info[2])
        free_memory = int(memory_info[3])
        
        return total_memory, used_memory, free_memory
    except Exception as e:
        print(f"Error while getting memory info: {e}")
        # 返回一些默认值以避免解包错误
        return -1, -1, -1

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


def safe_query_ball_point(kdtree, points, r=0):
    try:
        return kdtree.query_ball_point(points, r=r)
    except IndexError:
        return []


def monitor_memory():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    virtual_mem = psutil.virtual_memory()
    print(f"Memory usage: RSS = {mem_info.rss / (1024 ** 2)} MB, VMS = {mem_info.vms / (1024 ** 2)} MB")
    print(f"Total system memory: {virtual_mem.total / (1024 ** 2)} MB, Available system memory: {virtual_mem.available / (1024 ** 2)} MB")
    print(f"Percent used memory: {virtual_mem.percent}%")
    sys.stdout.flush()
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

def build_block_kdtree_for_block(sphpos, block_bounds, h_smooth_max, box_size):
    """
    为每个 block 构建带缓冲区的 KDTree，并返回该 block 的信息。
    
    :param sphpos: 粒子位置的数组。
    :param block_bounds: 当前 block 的边界 [(x_min, x_max), (y_min, y_max), (z_min, z_max)]。
    :param h_smooth_max: 每个 block 的缓冲区大小。
    :param box_size: 模拟盒子的总大小。
    :return: 包含 block 的 KDTree、粒子索引、边界和中心位置的字典。
    """
    x_min, x_max = block_bounds[0]
    y_min, y_max = block_bounds[1]
    z_min, z_max = block_bounds[2]

    # 扩展 block 边界，添加缓冲区
    x_min_buff = max(0, x_min - h_smooth_max)
    x_max_buff = min(box_size, x_max + h_smooth_max)
    y_min_buff = max(0, y_min - h_smooth_max)
    y_max_buff = min(box_size, y_max + h_smooth_max)
    z_min_buff = max(0, z_min - h_smooth_max)
    z_max_buff = min(box_size, z_max + h_smooth_max)

    # 查找属于当前 block 且在缓冲区域内的粒子索引
    block_mask = (
        (sphpos[:, 0] >= x_min_buff) & (sphpos[:, 0] < x_max_buff) &
        (sphpos[:, 1] >= y_min_buff) & (sphpos[:, 1] < y_max_buff) &
        (sphpos[:, 2] >= z_min_buff) & (sphpos[:, 2] < z_max_buff)
    )
    
    block_indices = np.where(block_mask)[0]  # 获得粒子在整个数据中的索引
    block_particles = sphpos[block_mask]  # 获得属于当前 block 的粒子位置

    if len(block_particles) > 0:
        # 构建 KDTree，注意这里 box_size 传入模拟盒子的大小，以考虑周期边界条件
        kdtree = cKDTree(block_particles, boxsize=box_size)
    else:
        kdtree = None

    # 计算 block 的中心位置
    block_center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
    return {
        'kdtree': kdtree,
        'block_indices': block_indices,
        'bounds': block_bounds,
        'center': block_center
    }

def build_block_kdtree_for_block(sphpos, SPHmass_cgs, f_e, Smoothlen, block_bounds, h_smooth_max, box_size):
    """
    为每个 block 构建带缓冲区的 KDTree，并返回该 block 的信息。
    """
    x_min, x_max = block_bounds[0]
    y_min, y_max = block_bounds[1]
    z_min, z_max = block_bounds[2]

    # 添加缓冲区
    x_min_buff = max(0, x_min - h_smooth_max)
    x_max_buff = min(box_size, x_max + h_smooth_max)
    y_min_buff = max(0, y_min - h_smooth_max)
    y_max_buff = min(box_size, y_max + h_smooth_max)
    z_min_buff = max(0, z_min - h_smooth_max)
    z_max_buff = min(box_size, z_max + h_smooth_max)

    block_mask = (
        (sphpos[:, 0] >= x_min_buff) & (sphpos[:, 0] < x_max_buff) &
        (sphpos[:, 1] >= y_min_buff) & (sphpos[:, 1] < y_max_buff) &
        (sphpos[:, 2] >= z_min_buff) & (sphpos[:, 2] < z_max_buff)
    )
    
    block_indices = np.where(block_mask)[0]
    block_particles = sphpos[block_mask]

    if len(block_particles) > 0:
        kdtree = cKDTree(block_particles, boxsize=box_size)
    else:
        kdtree = None

    return {
        'kdtree': kdtree,
        'block_indices': block_indices,
        'bounds': block_bounds,
        'SPHmass_cgs': SPHmass_cgs[block_indices],
        'f_e': f_e[block_indices],
        'Smoothlen': Smoothlen[block_indices]
    }
##########only block sphpos
def build_block_kdtrees_parallel(sphpos, block_size, box_size, h_smooth_max, output_dir, n_jobs=-1):
    """
    使用 joblib 并行构建带缓冲区的 block 的 KDTree，并将结果保存为内存映射文件。
    
    :param sphpos: 粒子位置的数组。
    :param block_size: 每个 block 的大小（例如 5 Mpc）。
    :param box_size: 模拟盒子的总大小（例如 100 Mpc）。
    :param h_smooth_max: 每个 block 的缓冲区大小。
    :param output_dir: 保存 KDTree 结果的目录。
    :param n_jobs: 并行处理的线程数，默认值为 -1（使用所有 CPU）。
    """
    num_blocks_per_axis = int(box_size // block_size)
    total_blocks = num_blocks_per_axis ** 3

    # 准备并行任务列表
    block_info = []
    for block_idx in range(total_blocks):
        # 计算 block 在三维空间的索引
        i = (block_idx // (num_blocks_per_axis * num_blocks_per_axis)) % num_blocks_per_axis
        j = (block_idx // num_blocks_per_axis) % num_blocks_per_axis
        k = block_idx % num_blocks_per_axis

        # 定义当前 block 的边界
        x_min = i * block_size
        x_max = (i + 1) * block_size
        y_min = j * block_size
        y_max = (j + 1) * block_size
        z_min = k * block_size
        z_max = (k + 1) * block_size
        block_bounds = [(x_min, x_max), (y_min, y_max), (z_min, z_max)]

        block_info.append((sphpos, block_bounds, h_smooth_max, box_size))

    # 使用 joblib 并行计算 KDTree，并结合 tqdm 显示进度条
    with tqdm(total=len(block_info)) as progress_bar:
        results = Parallel(n_jobs=n_jobs)(
            delayed(build_block_kdtree_for_block)(sphpos, block_bounds, h_smooth_max, box_size)
            for sphpos, block_bounds, h_smooth_max, box_size in block_info
        )
        progress_bar.update(len(block_info))
    # 保存到一个 npy 文件中
    for idx, result in enumerate(results):
        file_path = os.path.join(output_dir, f"block_{idx}.npy")
        np.save(file_path, result)  # 直接保存整个字典

    print("All blocks have been processed and saved.")

##########block everything  
def build_block_kdtrees_parallel(sphpos, SPHmass_cgs, f_e, Smoothlen, block_size, box_size, h_smooth_max, output_dir, n_jobs=-1, block_type="normal"):
    """
    使用 joblib 并行构建带缓冲区的 block 的 KDTree，并将结果分别保存。
    
    :param block_type: 指定数据类型 ("normal" 或 "joint") 以便区分保存的文件。
    """
    num_blocks_per_axis = int(box_size // block_size)
    total_blocks = num_blocks_per_axis ** 3

    block_info = []
    for block_idx in range(total_blocks):
        i = (block_idx // (num_blocks_per_axis * num_blocks_per_axis)) % num_blocks_per_axis
        j = (block_idx // num_blocks_per_axis) % num_blocks_per_axis
        k = block_idx % num_blocks_per_axis

        x_min = i * block_size
        x_max = (i + 1) * block_size
        y_min = j * block_size
        y_max = (j + 1) * block_size
        z_min = k * block_size
        z_max = (k + 1) * block_size
        block_bounds = [(x_min, x_max), (y_min, y_max), (z_min, z_max)]

        block_info.append((sphpos, SPHmass_cgs, f_e, Smoothlen, block_bounds, h_smooth_max, box_size))

    # 并行生成并保存每个 block 的数据
    with tqdm(total=len(block_info)) as progress_bar:
        results = Parallel(n_jobs=n_jobs)(
            delayed(build_block_kdtree_for_block)(sphpos, SPHmass_cgs, f_e, Smoothlen, block_bounds, h_smooth_max, box_size)
            for sphpos, SPHmass_cgs, f_e, Smoothlen, block_bounds, h_smooth_max, box_size in block_info
        )
        progress_bar.update(len(block_info))

    for idx, result in enumerate(results):
        # 根据 block_type 设置文件名
        if block_type == "joint":
            file_name = f"block_joint_{idx}.pkl"
        else:
            file_name = f"block_{idx}.pkl"
        
        file_path = os.path.join(output_dir, file_name)
        with open(file_path, "wb") as f:
            pickle.dump(result, f)
            f.flush()
            os.fsync(f.fileno()) 

    print(f"All {block_type} blocks have been processed and saved.")


def load_block_info(storage_path):
    """
    Load all block information (kdtree, indices, bounds, centers) from storage.
    """
    block_info = []
    for file_name in os.listdir(storage_path):
        if file_name.startswith("block_") and file_name.endswith(".npy"):
            block_data = np.load(os.path.join(storage_path, file_name), allow_pickle=True).item()
            block_info.append(block_data)
    return block_info


def find_nearest_block(block_info, bin_center):
    """
    Find the nearest block to a given bin center based on block bounds.
    """
    for block in block_info:
        x_min, x_max = block['bounds'][0]
        y_min, y_max = block['bounds'][1]
        z_min, z_max = block['bounds'][2]
        if (x_min <= bin_center[0] < x_max and
            y_min <= bin_center[1] < y_max and
            z_min <= bin_center[2] < z_max):
            return block
    return None

def calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, block_info, h_smooth_max, SPHmass_cgs, f_e, mp, Smoothlen, n_bins):
    """
    Calculate electron number density (ne) for a given bin based on nearby particles.
    """
    ne_LC_shifted_k_i = 0
    bin_center = LC_shifted[k][i]

    # 找到与 bin_center 最邻近的 block
    nearest_block = find_nearest_block(block_info, bin_center)
    if nearest_block is None or nearest_block['kdtree'] is None:
        return ne_LC_shifted_k_i

    # 从该 block 的 KDTree 中检索对 bin_center 有贡献的粒子
    kdtree = nearest_block['kdtree']
    idx_search = kdtree.query_ball_point(bin_center, r=h_smooth_max)

    # 计算电子数密度
    for j in idx_search:
        if j >= len(SPHmass_cgs) or j >= len(f_e) or j >= len(Smoothlen):
            continue
        distance = np.linalg.norm(bin_center - nearest_block['kdtree'].data[j])
        if distance >= Smoothlen[j]:
            continue
        weight = M6(distance * MpcTocm, 0, Smoothlen[j] * MpcTocm, 3)
        ne_LC_shifted_k_i += SPHmass_cgs[j] * f_e[j] / mp * weight

    return ne_LC_shifted_k_i



def load_block_info_for_bin_center(block_info_dir, bin_center, block_size, box_size, block_type="normal"):
    num_blocks_per_axis = int(box_size // block_size)
    i = int(bin_center[0] // block_size)
    j = int(bin_center[1] // block_size)
    k = int(bin_center[2] // block_size)
    block_idx = i * num_blocks_per_axis**2 + j * num_blocks_per_axis + k

    if block_type == "joint":
        file_name = f"block_joint_{block_idx}.pkl"
    else:
        file_name = f"block_{block_idx}.pkl"

    file_path = os.path.join(block_info_dir, file_name)

    # 检查文件是否为空或不完整
    if os.path.getsize(file_path) == 0:
        print(f"Warning: {file_path} is empty.")
        return None
    lock_path = file_path + ".lock"
    with FileLock(lock_path):
        try:
            with open(file_path, "rb") as f:
                block_info = pickle.load(f)
            if 'sphpos' not in block_info or not block_info['sphpos']:
                return None
        except (FileNotFoundError, EOFError, KeyError) as e:
            print(f"Error loading {file_path}: {e}")
            return None

    return block_info
def load_block_info_for_bin_center(block_info_dir, bin_center, block_size, box_size, block_type="normal"):
    """
    根据 bin_center 的位置加载所需的 block_info。
    :param block_info_dir: block 信息文件所在的目录。
    :param bin_center: 当前 bin 的中心位置。
    :param block_size: 每个 block 的大小。
    :param box_size: 模拟盒子的总大小。
    :param block_type: 'normal' 表示普通 block，'joint' 表示连接区域的 block。
    :return: 加载的 block 信息。
    """
    num_blocks_per_axis = int(box_size // block_size)
    i = int(bin_center[0] // block_size)
    j = int(bin_center[1] // block_size)
    k = int(bin_center[2] // block_size)
    block_idx = i * num_blocks_per_axis**2 + j * num_blocks_per_axis + k

    if block_type == "joint":
        file_name = f"block_joint_{block_idx}.pkl"
    else:
        file_name = f"block_{block_idx}.pkl"
        
    file_path = os.path.join(block_info_dir, file_name)
    # 检查文件是否为空或不完整
    if os.path.getsize(file_path) == 0:
        print(f"Warning: {file_path} is empty.")
        return None
    lock_path = file_path + ".lock"
    # 使用 FileLock 确保文件的并发访问
    with FileLock(lock_path):
        try:
            # 检查文件是否存在或是否为空
            if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
                #print(f"Warning: {file_path} is empty or does not exist.")
                return None

            # 加载文件内容
            with open(file_path, "rb") as f:
                block_info = pickle.load(f)
            
            # 检查是否有粒子数据
            if 'sphpos' not in block_info or not block_info['sphpos']:
                #print(f"No particle data in {file_path}.")
                return None

        except (FileNotFoundError, EOFError, KeyError, pickle.UnpicklingError) as e:
            print(f"Error loading {file_path}: {e}")
            return None
        
    return block_info




def load_block_info_for_bin_center(block_info_dir, bin_center, block_size, box_size, block_type="normal"):
    num_blocks_per_axis = int(box_size // block_size)
    i = int(bin_center[0] // block_size)
    j = int(bin_center[1] // block_size)
    k = int(bin_center[2] // block_size)
    block_idx = i * num_blocks_per_axis**2 + j * num_blocks_per_axis + k

    if block_type == "joint":
        file_name = f"block_joint_{block_idx}.pkl"
    else:
        file_name = f"block_{block_idx}.pkl"
        
    file_path = os.path.join(block_info_dir, file_name)

    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        logging.warning(f"Block file {file_path} is missing or empty.")
        return None

    lock_path = file_path + ".lock"
    with FileLock(lock_path, timeout=10):
        try:
            with open(file_path, "rb") as f:
                block_info = pickle.load(f)

            if 'sphpos' not in block_info or not block_info['sphpos']:
                logging.info(f"Block {block_idx} has no particle data.")
                return None

            if DEBUG_MODE:
                logging.debug(f"Block {block_idx} contains {len(block_info['sphpos'])} particles.")
                logging.debug(f"Sample positions: {block_info['sphpos'][:5]}")

        except (FileNotFoundError, EOFError, pickle.UnpicklingError) as e:
            logging.error(f"Error loading block {block_idx} at {file_path}: {e}")
            return None

    return block_info

def calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, block_info_dir, h_smooth_max, mp, n_bins, block_size, box_size, h, block_type="normal"):
    """
    Calculate electron number density (ne) for a given bin based on nearby particles.
    """
    ne_LC_shifted_k_i = 0
    bin_center = LC_shifted[k][i]
    bin_center_h = bin_center*h
    box_size_h = box_size*h
    h_smooth_max_h = h_smooth_max*h
    # 根据 block_type 加载相应的 block_info
    nearest_block = load_block_info_for_bin_center(block_info_dir, bin_center_h, block_size, box_size_h, block_type=block_type)
    if nearest_block is None or nearest_block['kdtree'] is None:
        return ne_LC_shifted_k_i

    # 从该 block 的 KDTree 中检索对 bin_center 有贡献的粒子
    kdtree = nearest_block['kdtree']
    idx_search = kdtree.query_ball_point(bin_center_h, r=h_smooth_max_h)

    # 计算电子数密度
    for j in idx_search:
        distance = np.linalg.norm(bin_center - nearest_block['kdtree'].data[j]/h)
        if distance >= nearest_block['Smoothlen'][j]/h:
            continue
        weight = M6(distance * MpcTocm, 0, nearest_block['Smoothlen'][j]/h * MpcTocm, 3)
        ne_LC_shifted_k_i += nearest_block['SPHmass_cgs'][j] * nearest_block['f_e'][j] / mp * weight

    return ne_LC_shifted_k_i


def string_to_number(s):
    return sum([ord(char) for char in s])



def create_task_ranges(n_bins, num_threads):
    # Calculate the base number of bins per thread
    base_bins_per_thread = n_bins // num_threads
    # Calculate the number of threads that need to handle an extra bin
    extra_bins = n_bins % num_threads

    task_ranges = []
    start = 0

    for i in range(num_threads):
        # Each of the first 'extra_bins' threads will handle 'base_bins_per_thread + 1' bins
        if i < extra_bins:
            end = start + base_bins_per_thread + 1
        else:
            end = start + base_bins_per_thread
        
        if start < n_bins:
            task_ranges.append((start, min(end, n_bins)))
        
        start = end
    
    return task_ranges





###############################Joblib###########################
def process_function(rank, start_task, end_task, n_bins, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen, num_threads):
    if rank == 0 or rank == 1:
        print(f"Process {rank}: Starting tasks from {start_task} to {end_task}")
        sys.stdout.flush()
        monitor_memory()
        
    all_results = []
    for task in range(start_task, end_task):
        k = task
        results_for_current_LC = [0] * n_bins  # 初始化为0，表示累加结果

        # Split the task range for threading
        task_ranges = create_task_ranges(n_bins, num_threads)
        
        def thread_function(task_range):
            local_results = [0] * (task_range[1] - task_range[0])  # 线程局部结果
            for i in range(task_range[0], task_range[1]):
                result = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen, n_bins)
                local_results[i - task_range[0]] += result  # 累加结果到局部位置
            return local_results
        # 在主线程中创建进度条
        with tqdm(total=len(task_ranges), desc=f"Rank {rank} Task {task}") as pbar:
            parallel_results = Parallel(n_jobs=num_threads, timeout=360000)(delayed(thread_function)(task_range) for task_range in task_ranges)
            for local_results in parallel_results:
                for idx, result in enumerate(local_results):
                    results_for_current_LC[idx + task_ranges[0][0]] += result  # 累加结果到正确位置
                pbar.update()

        all_results.append(results_for_current_LC)
        if rank == 0 or rank == 1:
            print(f"Process {rank}, Task {task}: Completed computation with {len(results_for_current_LC)} results in results_for_current_LC")
            sys.stdout.flush()
            monitor_memory()
    
    return all_results

###############################Joblib chunk###########################
def process_function(rank, start_task, end_task, n_bins, LC_shifted, block_info, h_smooth_max, SPHmass_cgs, f_e, mp, Smoothlen, num_threads):
    if rank == 0 or rank == 1:
        print(f"Process {rank}: Starting tasks from {start_task} to {end_task}")
        sys.stdout.flush()
        monitor_memory()
        
    all_results = []
    chunk_size = len(SPHmass_cgs) // 1  # 将数据分成块
    
    for task in range(start_task, end_task):
        k = task
        results_for_current_LC = [0] * n_bins  # 初始化为0，表示累加结果

        def calc_chunk(task_range):
            local_results = [0] * (task_range[1] - task_range[0])  # 局部结果初始化
            for i in range(task_range[0], task_range[1]):
                result = calc_ne_LC_shifted_no_Ion(
                    k, i, LC_shifted, block_info, h_smooth_max,
                    SPHmass_cgs, f_e, mp, Smoothlen, n_bins
                )
                local_results[i - task_range[0]] += result
            return local_results

        task_ranges = create_task_ranges(n_bins, num_threads)

        with tqdm(total=len(task_ranges), desc=f"Rank {rank} Task {task}") as pbar:
            parallel_results = Parallel(n_jobs=num_threads, timeout=360000)(
                delayed(calc_chunk)(task_range) for task_range in task_ranges
            )
            for local_results in parallel_results:
                for idx, result in enumerate(local_results):
                    results_for_current_LC[idx + task_ranges[0][0]] += result
                pbar.update(1)

        all_results.append(results_for_current_LC)
        if rank == 0 or rank == 1:
            print(f"Process {rank}, Task {task}: Completed computation with {len(results_for_current_LC)} results in results_for_current_LC")
            sys.stdout.flush()
            monitor_memory()
    
    return all_results

###########Block everything
def process_function(rank, start_task, end_task, n_bins, LC_shifted, block_info_dir, h_smooth_max, mp, num_threads, block_size, box_size, h = 0.67, block_type="normal"):
    """
    处理计算任务的主函数。
    """
    if rank == 0 or rank == 1:
        print(f"Process {rank}: Starting tasks from {start_task} to {end_task}")
        sys.stdout.flush()
        monitor_memory()
        
    all_results = []

    for task in range(start_task, end_task):
        k = task
        results_for_current_LC = [0] * n_bins

        def calc_chunk(task_range):
            local_results = [0] * (task_range[1] - task_range[0])
            for i in range(task_range[0], task_range[1]):
                result = calc_ne_LC_shifted_no_Ion(
                    k, i, LC_shifted, block_info_dir, h_smooth_max, mp, n_bins,
                    block_size, box_size, h, block_type=block_type
                )
                local_results[i - task_range[0]] += result
            return local_results

        # 生成任务范围
        task_ranges = create_task_ranges(n_bins, num_threads)

        # 使用并行处理和进度条
        with tqdm(total=len(task_ranges), desc=f"Rank {rank} Task {task}") as pbar:
            parallel_results = Parallel(n_jobs=num_threads, timeout=360000)(
                delayed(calc_chunk)(task_range) for task_range in task_ranges
            )
            for local_results in parallel_results:
                for idx, result in enumerate(local_results):
                    results_for_current_LC[idx + task_ranges[0][0]] += result
                pbar.update(1)

        all_results.append(results_for_current_LC)
        
        if rank == 0 or rank == 1:
            print(f"Process {rank}, Task {task}: Completed computation with {len(results_for_current_LC)} results in results_for_current_LC")
            sys.stdout.flush()
            monitor_memory()
    
    return all_results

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
file_N_min = 19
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
z_max = 0.02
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
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
snapfile_len = len(snapfile)
# 读取当前节点上的CPU数量
cpu_count = psutil.cpu_count()
print(f"Rank: {rank}, Size: {size}, CPU Count: {cpu_count}")
# Ensure that the minimum number of files each rank handles is at least 1.
# Distribute the remainder among the first few ranks.
base_per_rank = snapfile_len // size
remainder = snapfile_len % size

start_idx = rank * base_per_rank
end_idx = start_idx + base_per_rank + remainder
if start_idx < snapfile_len:
    print("Rank:", rank, "Start index:", start_idx, "End index:", end_idx)
    sys.stdout.flush()

print("start data reading")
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


print("data_file_over")
sys.stdout.flush()
total, used, free = get_free_memory()
print(f"Rank: {rank}, Memory Status - Total: {total}MB, Used: {used}MB, Free: {free}MB at end of key-loop")
sys.stdout.flush()
main_rank = 0

# computing radial profiles
# log radius
#for i in range(len(snapfile)):
#    r2 \
#        = (data[i]["sphpos"].T[0] - data[i]["halopos"][0][0])**2 \
#       + (data[i]["sphpos"].T[1] - data[i]["halopos"][0][1])**2\
#       + (data[i]["sphpos"].T[2] - data[i]["halopos"][0][2])**2
#    data[i]["sphX"] = data[i]["sphpos"].T[0] 
#    data[i]["sphY"] = data[i]["sphpos"].T[1] 
#    data[i]["sphZ"] = data[i]["sphpos"].T[2] 
print("Finish the data-reading part")
print("Boxsize = " , Boxsize )
sys.stdout.flush


os.environ['PYTHONIOENCODING'] = 'UTF-8'
Snap_num = len(snapfile)
MpcTocm = 3.08567758*10**24

print("Start the DM_IGM calucalte part")
sys.stdout.flush()
#The shifted coordinates when light cone passes through 1 BOX
X_Bound_shift = 0
Y_Bound_shift = 0
Z_Bound_shift = 0
X_num = 30
Y_num = 30
LC_num = 900
n_bins = 300
num_threads = 50  # Number of threads per process
z_temp_tot = []
z_list_tot =  []
a_list_tot = []
dz_tot = []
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
mp = m_p.to(u.g).value
block_size = 5.0  # Mpc
mem = Memory(temporary_path, verbose=0)
# 为每个快照 ii 保存 memmap

rank = comm.Get_rank()  # 如果你使用 MPI 环境
Snap_num = len(data)    # 假设 Snap_num 表示快照数量
for ii in range(Snap_num):
    if rank == 0:
     # 仅在 rank == 0 的情况下进行数据保存
        # 检查每个需要的物理量是否为空
        required_keys = ["sphpos", "smoothlen", "sphmass", "rho", "n_e"]
        for key in required_keys:
            if key not in data[ii] or data[ii][key] is None or len(data[ii][key]) == 0:
                print(f"Error: '{key}' is missing or empty in data[{ii}]")
                sys.stdout.flush()
                raise ValueError(f"Data missing or empty for key '{key}' in data[{ii}]")

        save_to_memmap(data, scaling, ii)
    print("All memmap files have been saved by rank 0.")
    sys.stdout.flush()
    # 所有进程都需要同步，确保 rank 0 完成 memmap 文件的保存
    comm.Barrier()  # 在 MPI 环境中使用 Barrier 确保 rank 0 完成文件保存
# 更新代码以使用 memmap 文件
for ii in range(Snap_num):
    ne_LC_shifted = np.zeros([LC_num, n_bins])
    ne_LC_Ion_shifted = np.zeros([LC_num, n_bins])
    DM_IGM_LC = np.zeros([LC_num, DM_IGM_num]) 
    Lbox =  Boxsize / h
    L = Lbox
    print("Start the DM calculate part of {}".format(snapfile[ii][0]))
    sys.stdout.flush()
    
    # 读取 memmap 文件中的数据
    sphpos = np.memmap(os.path.join(temporary_path, f"sphpos_{ii}.dat"), dtype='float64', mode='r', shape=(data[ii]["sphpos"].shape))
    Smoothlen = np.memmap(os.path.join(temporary_path, f"smoothlen_{ii}.dat"), dtype='float64', mode='r', shape=(data[ii]['smoothlen'].shape))
    sphmass = np.memmap(os.path.join(temporary_path, f"sphmass_{ii}.dat"), dtype='float64', mode='r', shape=(data[ii]["sphmass"].shape))
    rho = np.memmap(os.path.join(temporary_path, f"rho_{ii}.dat"), dtype='float64', mode='r', shape=(data[ii]["rho"].shape))
    f_e = np.memmap(os.path.join(temporary_path, f"n_e_{ii}.dat"), dtype='float64', mode='r', shape=(data[ii]["n_e"].shape))
    Smoothlen = np.array(Smoothlen, copy=True)
    sphpos = np.array(sphpos, copy=True)
    sphmass = np.array(sphmass, copy=True)
    rho = np.array(rho, copy=True)
    f_e = np.array(f_e, copy=True)
    # 将 Smoothlen 复制为可修改的数组
    print("a_scaling:", scaling[ii]["a"])
    print(f"sphpos max: {np.max(sphpos)}")

    # 初始化 bin 和 box 参数
    sphX_bins = np.linspace(0, Boxsize, Bin_num)
    sphY_bins = np.linspace(0, Boxsize, Bin_num)
    sphZ_bins = np.linspace(0, Boxsize, Bin_num)
    bin_size = Boxsize / Bin_num
    dx = sphX_bins[1] - sphX_bins[0]
    dy = sphY_bins[1] - sphY_bins[0]
    dz = sphZ_bins[1] - sphZ_bins[0]
    diag = np.sqrt(2) / 2 * dx
    
    for i in range(len(Smoothlen)):
        Smoothlen[i] = max(Smoothlen[i], diag)
    print("Smoothlen size:", len(Smoothlen))
    sys.stdout.flush()

    sphX = sphpos.T[0]
    sphY = sphpos.T[1]
    sphZ = sphpos.T[2]
    
    dS = bin_size**2
    dV = (bin_size * MpcTocm)**3
    SPHmass_cgs = sphmass * SPHmasstocgs
    SPHrho = rho * SPHdensitytocgs  # density
    h_smooth_max = np.max(Smoothlen)
    print("before del data[ii]:")
    monitor_memory()
    del data, sphmass, rho
#   build_block_kdtrees_parallel(sphpos, block_size, Lbox, h_smooth_max, temporary_path, num_threads)
    build_block_kdtrees_parallel(
        sphpos=sphpos*h,
        SPHmass_cgs=SPHmass_cgs,
        f_e=f_e,
        Smoothlen=Smoothlen*h,
        block_size=block_size,
        box_size=Boxsize,
        h_smooth_max=h_smooth_max*h,
        output_dir=temporary_path,
        n_jobs=num_threads,
        block_type="normal"
    )  
    #del SPHmass_o
    comm.Barrier()
    print(f"rank {rank} After del data[ii]:")
    # 检查内存使用情况
    gc.collect()  # 强制进行垃圾回收
    monitor_memory()
    #f_nHI = data[ii]['n_HI']
    #f_nHII = data[ii]['n_HII']
    #f_nHeI = data[ii]['n_HeI']
    #f_nHeII = data[ii]['n_HeII']
    #f_nHeIII = data[ii]['n_HeIII']
    z_low = redshifts[ii]
    z_up = redshifts[ii+1]
    # 达到高红移处，对两个BOX进行重叠处理
    random_num_0_2 = 0
    m = 0
    n = 0
    o = 0
    # 达到高红移处，对两个BOX进行重叠处理
    while (z_temp < z_up):
        if rank == 0: 
            print(f"rank {rank}: z_temp<z_up")
            sys.stdout.flush()
            print(f"rank {rank}: z_temp = {z_temp}")
            sys.stdout.flush()
            print(f"rank {rank}: z_up = {z_up}")
            sys.stdout.flush()
        if rank == 0:       
            d_index = np.zeros(3)
            d_index[0] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
            d_index[1] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
            d_index[2] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
            random_num_0_2 = random.randint(0, 2)
            d_index[random_num_0_2] = 1*np.sign(d_index[random_num_0_2])
            major_axis = d_index[random_num_0_2]
            m = 1/d_index[0]
            n = 1/d_index[1]
            o = 1/d_index[2]
            #random_num_0_2 = comm.bcast(random_num_0_2, root=0)
            #m = comm.bcast(m, root=0)
            #n = comm.bcast(n, root=0)
            #o = comm.bcast(o, root=0)
        random_num_0_2 = comm.bcast(random_num_0_2 if rank == 0 else None, root=0)
        m = comm.bcast(m if rank == 0 else None, root=0)
        n = comm.bcast(n if rank == 0 else None, root=0)
        o = comm.bcast(o if rank == 0 else None, root=0)
        major_axis = comm.bcast(major_axis if rank == 0 else None, root=0)
        print(f"m ,n, o: {m, n ,o}")
        sys.stdout.flush()
        LOS = np.array([L/m, L/n, L/o])
        nmo = n * m * o
        mo = m*o
        no = n*o
        nm = m*n
        #image = np.array([n*L, m*L, nm*L])
        print("m,n,o, LOS = ", m, n, o, LOS)
        sys.stdout.flush()  
        # Calculate unit vectors in new coordinate system
        u3 = (np.array([no, mo, nm]) / (no**2 + mo**2 + nm**2)**0.5)
        axis = np.argmin([no, mo, nm])
        u1 = np.zeros(3)
        u1[axis] = 1
        u1 = np.cross(u1, u3)
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(u3, u1)
        u2 /= np.linalg.norm(u2)


        if random_num_0_2 == 0:  #YZ Plane
            delta_alpha = 1/n
            delta_delta = 1/o
            # Calculate field limits
            alpha_max = np.arctan(delta_alpha/2)
            delta_max = np.arctan(delta_alpha/2)
        elif random_num_0_2 == 1: #XZ Plane
            delta_alpha = 1/m
            delta_delta = 1/o
            # Calculate field limits
            alpha_max = np.arctan(delta_alpha/2)
            delta_max = np.arctan(delta_alpha/2)
        elif random_num_0_2 == 2: #XY Plane
            delta_alpha = 1/m
            delta_delta = 1/n
            # Calculate field limits
            alpha_max = np.arctan(delta_alpha/2)
            delta_max = np.arctan(delta_alpha/2)

        LC_length = sqrt(sum(LOS**2))
        #Calculate the new system 
        #tan_alpha = np.sum(sphpos * u1, axis=1) / np.sum(sphpos * u3, axis=1)
        #tan_delta = np.sum(sphpos * u2, axis=1) / np.sum(sphpos * u3, axis=1)
        # Select light cone within field limits
        #in_field = np.abs(tan_alpha) <= alpha_max
        #in_field &= np.abs(tan_delta) <= delta_max


        Bin_edges = np.linspace(0, LC_length, n_bins+1)
        Bin_edges_shifted = np.linspace(LC_length_total, LC_length_total+LC_length, n_bins+1)
        Bin_centers = (Bin_edges[:-1] + Bin_edges[1:]) / 2
        Bin_centers_shifted = (Bin_edges_shifted[:-1] + Bin_edges_shifted[1:]) / 2
        if rank == 0: 
            print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
            sys.stdout.flush()
            print("  Bin_centers  =",   Bin_centers_shifted)
            sys.stdout.flush()
            print("  LC_length  =",   LC_length )
            sys.stdout.flush()
        Bin_centers_shifted_tot.append(Bin_centers_shifted)
        Bin_centers_pos = np.array([u3*x for x in Bin_centers])
        h_smooth_max = np.max(Smoothlen)
        if rank == 0: 
            print(f"max_smoothlen: {h_smooth_max}")
        #h_smooth_max = 5
        X_shift = np.linspace(0, Lbox, X_num+1)
        Y_shift = np.linspace(0, Lbox, Y_num+1)
        LC_origin = np.zeros([(X_num)*(Y_num),3])
        for i in range(X_num):
            for j in range(Y_num):
                LC_origin[i*Y_num+j, 0] = X_shift[i] + X_Bound_shift
                LC_origin[i*Y_num+j, 1] = Y_shift[j] + Y_Bound_shift
                LC_origin[i*Y_num+j, 2] = Z_Bound_shift
        LC_shifted = np.array([Bin_centers_pos+x for x in LC_origin])
        # Apply periodic boundary conditions to the x and y coordinates
        LC_shifted[:, :, 0] %= Lbox
        LC_shifted[:, :, 1] %= Lbox
        LC_shifted[:, :, 2] %= Lbox
        if ii == 0:
            LC_1000_1 = LC_shifted
        # Apply wrap-around for x and y coordinates that are less than 0
        LC_shifted[:, :, 0] += Lbox * (LC_shifted[:, :, 0] < 0)
        LC_shifted[:, :, 1] += Lbox * (LC_shifted[:, :, 1] < 0)
        LC_shifted[:, :, 2] += Lbox * (LC_shifted[:, :, 2] < 0)

        #################### 大尺度结构#################
        z_list = np.array([output1 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #redshift
        a_list = np.array([output2 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #scale factor
        dz = np.zeros(len(z_list))
        dz =  z_list[1:] - z_list[:-1]
        z_list_tot.append(z_list)
        a_list_tot.append(a_list)
        dz_tot.append(z_list[1:] - z_list[:-1])
        if rank == 0: 
            print("  LC_length  =",   LC_length )
            sys.stdout.flush()
            #comm = MPI.COMM_WORLD
            #rank = comm.Get_rank()  # 获取当前进程的编号
            #size = comm.Get_size()  # 获取总进程数
            print(f"rank {rank}:size: {size}")
            sys.stdout.flush()
        # 根据光锥数量分配任务
        #tasks_per_process = LC_num // work_size

        #start_task = rank * tasks_per_process
        #if rank == work_size - 1:  # 最后一个进程
        #    end_task = LC_num
        #else:
        #    end_task = start_task + tasks_per_process
        #print(f"rank {rank}: start_task, end_task: {start_task}, {end_task}")
        #sys.stdout.flush()
        #all_results = []

        # 为每个进程分配任务
        #for task in range(start_task, end_task):
        #    k = task
        #    results_for_current_LC = []
        #    for i in range(n_bins):
        #        result = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen)
                #print(f"result : {result }")
        #        sys.stdout.flush()
        #        results_for_current_LC.append(result)
        #    all_results.append(results_for_current_LC)


        # Calculate tasks per process
        tasks_per_process = LC_num // work_size
        print(f"Main: LC_num = {LC_num}, work_size = {work_size}, tasks_per_process = {tasks_per_process}")
        start_task = rank * tasks_per_process
        end_task = start_task + tasks_per_process if rank != work_size - 1 else LC_num

        print(f"rank {rank}: start_task, end_task: {start_task}, {end_task}")
        sys.stdout.flush()

        # Assume other necessary variables like LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen are already defined

        # Process tasks
        #all_results = process_function(rank, start_task, end_task, n_bins, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen, num_threads)
        # 假设其他必要变量如 rank, start_task, end_task, n_bins, LC_shifted, h_smooth_max, mp, num_threads 已经定义
        # 调用 process_function 时，传入 block_info_dir 而不是整个 block_info
        all_results = process_function(
            rank=rank,
            start_task=start_task,
            end_task=end_task,
            n_bins=n_bins,
            LC_shifted=LC_shifted,
            block_info_dir=temporary_path,  # 更新为 block_info 文件所在的目录路径
            h_smooth_max=h_smooth_max,
            mp=mp,
            num_threads=num_threads,
            block_size=block_size,
            box_size=Lbox,
            h = h,
            block_type="normal"  # 或 "joint"，根据计算区域的需求设置
        )

        # Collect results from all processes
        print(f"rank: {rank}: Root: gather start.")
        sys.stdout.flush()
        gathered_results = comm.gather(all_results, root=0)
        print(f"rank: {rank}: Root: gather completed.")
        sys.stdout.flush()
        if rank == 0:  # 主进程
            print(f"gathered_results:{gathered_results}")
            sys.stdout.flush()
            gathered_results = [result for result in gathered_results if result is not None]
            print(f"gathered_results:{gathered_results}")
            sys.stdout.flush()
            ne_LC_shifted = np.zeros((LC_num, n_bins))
            idx = 0  # 追踪当前处理的k
            for proc_results in gathered_results:  # 对于每个进程的结果
                for LC_results in proc_results:  # 对于每个LC的结果
                    for i in range(n_bins):
                        ne_LC_shifted[idx][i] = LC_results[i]
                    idx += 1
            # 针对ne_LC_shifted的后处理
            for i in range(LC_num):
                for j in range(DM_IGM_num-1):
                    if len(DM_IGM_LC_tot) == 0:
                        DM_IGM_LC[i][0] = c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                    else:
                        DM_IGM_LC[i][0] = DM_IGM_LC_tot[len(DM_IGM_LC_tot)-1][i][-1] +  c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                    DM_IGM_LC[i][j+1] = DM_IGM_LC[i][j] + c/H_0*ne_LC_shifted[i][j+1]*(1+z_list[j+1])*dz[j+1]/np.sqrt(Omega_0*(1+z_list[j+1])**3+Omega_Lambda)*1e6
            #print(f"DM_IGM_LC:{DM_IGM_LC}")
            #sys.stdout.flush()
            ne_LC_shifted_tot.append(copy.copy(ne_LC_shifted))
            DM_IGM_LC_tot.append(copy.copy(DM_IGM_LC))

        X_Bound_shift += L/(m*(random_num_0_2 != 0) + np.sign(m)*(random_num_0_2 == 0))
        Y_Bound_shift += L/(n*(random_num_0_2 != 1) + np.sign(n)*(random_num_0_2 == 1))
        Z_Bound_shift += L/(o*(random_num_0_2 != 2) + np.sign(o)*(random_num_0_2 == 2))
        if rank == 0:
            print("Before update: LC_length_total =", LC_length_total)
            sys.stdout.flush()
            print("LC_length =", LC_length)
            sys.stdout.flush()
        LC_length_total +=  LC_length
        if rank == 0:
            print("After update: LC_length_total =", LC_length_total)
            print("LC_length =", LC_length)
            sys.stdout.flush()
            print("z_low: ", z_low, "z_up: ", z_up, "z_temp: ", z_temp)
            sys.stdout.flush()
        D_C_up = comoving_distance(z_up)
        D_C = comoving_distance(z_temp)
        if rank == 0:
            print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total,  "LC_length: ", LC_length)
            sys.stdout.flush()
        z_temp,_ = find_redshift_and_scale_factor(LC_length_total)
        z_temp = comm.bcast(z_temp if rank == 0 else None, root=0)
        D_C = comoving_distance(z_temp)
        z_temp_tot.append(z_temp)
        if rank == 0:
            print("Bound = ", X_Bound_shift,Y_Bound_shift,Z_Bound_shift )
            sys.stdout.flush()
            print("z_low: ", z_low, "z_up: ", z_up, "z_temp_update: ", z_temp)
            sys.stdout.flush()
            print("D_C_up: ", D_C_up, "DC_update: ", D_C , "LC_length_total_update: ", LC_length_total )
            sys.stdout.flush()

        index_z += 1
    sphpos_joint_tot = []
    SPHmass_cgs_joint_tot = []
    SPHrho_joint_tot = []
    f_e_joint_tot = []
    #f_nHII_joint_tot = []
    #f_nHeII_joint_tot = []
    #f_nHeIII_joint_tot = []
    Smoothlen_joint_tot = []
    if (z_temp >= z_up) & (z_temp<z_max):
        if rank == 0: 
            print("z_temp>=z_up")
            print("z_temp",z_temp)
            print("z_up",z_up)
            sys.stdout.flush()
        # 计算重叠区域的范围（立方体边长）
        overlap_range = 10.0  # 重叠区域为一个立方体，边长为10Mpc
        # 计算重叠区域的起始和结束坐标
            # 计算重叠区域的起始和结束坐标
        #SPHmass_o_low = SPHmass_o
        #SPHrho_low = SPHrho
        # 加载 `memmap` 文件
        sphpos_up = np.memmap(os.path.join(temp_dir, f"sphpos_{ii+1}.dat"), dtype='float64', mode='r', shape=(data[ii+1]['sphpos'].shape))
        sphmass_up = np.memmap(os.path.join(temp_dir, f"sphmass_{ii+1}.dat"), dtype='float64', mode='r', shape=(data[ii+1]["sphmass"].shape))
        rho_up = np.memmap(os.path.join(temp_dir, f"rho_{ii+1}.dat"), dtype='float64', mode='r', shape=(data[ii+1]["rho"].shape))
        f_e_up = np.memmap(os.path.join(temp_dir, f"n_e_{ii+1}.dat"), dtype='float64', mode='r', shape=(data[ii+1]['n_e'].shape))
        Smoothlen_up = np.memmap(os.path.join(temp_dir, f"smoothlen_{ii+1}.dat"), dtype='float64', mode='r', shape=(data[ii+1]['smoothlen'].shape))
        # 打印和监控内存情况
        Smoothlen_up = np.array(Smoothlen_up, copy=True)
        sphpos_up = np.array(sphpos_up, copy=True)
        sphmass_up = np.array(sphmass_up, copy=True)
        rho_up = np.array(rho_up, copy=True)
        f_e_up = np.array(f_e_up, copy=True)
        sphX = sphpos.T[0]
        sphY = sphpos.T[1]
        sphZ = sphpos.T[2]
        
        dS = bin_size**2
        dV = (bin_size * MpcTocm)**3
        SPHmass_cgs_up = sphmass_up * SPHmasstocgs
        SPHrho_up = rho_up * SPHdensitytocgs  # density
        h_smooth_max_up = np.max(Smoothlen_up) 
        print("before del data[ii+1]:")
        monitor_memory()
        del data[ii+1]["n_e"], data[ii+1]["rho"], data[ii+1]["sphmass"], data[ii+1]['smoothlen'], sphmass_up, rho_up
        #del SPHmass_o, SPHmass_o_up 
        gc.collect()  # 强制进行垃圾回收
        print("After del data[ii+1]:")
        monitor_memory()
        for i in range(len(Smoothlen_up)):
            Smoothlen_up[i] = max(Smoothlen_up[i], diag)   
        Lbox = Boxsize
        kdtree_low = cKDTree(sphpos)
        kdtree_up = cKDTree(sphpos_up)
        indices_low_tot = []
        indices_up_tot = []
    
        LC_length = sqrt(sum(LOS**2))-overlap_range/2
        L_ratio = LC_length/sqrt(sum(LOS**2))
        #Calculate the new system
        Bin_edges = np.linspace(0, LC_length, n_bins+1)
        Bin_edges_shifted = np.linspace(LC_length_total, LC_length_total+LC_length, n_bins+1)
        Bin_centers_shifted = (Bin_edges_shifted[:-1] + Bin_edges_shifted[1:]) / 2
        Bin_centers = (Bin_edges[:-1] + Bin_edges[1:]) / 2
        #print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
        #print("  Bin_centers  =",   Bin_centers_shifted)
        #print("  LC_length  =",   LC_length )
        Bin_centers_shifted_tot.append(Bin_centers_shifted)
        Bin_centers_pos = np.array([u3*x for x in Bin_centers])
        if rank == 0: 
            print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
            print("  Bin_centers  =",   Bin_centers_shifted)
            print("  LC_length  =",   LC_length )
            sys.stdout.flush()
        h_smooth_max = np.max(Smoothlen)
        h_smooth_max_up = np.max(Smoothlen_up)
        h_smooth_max = max(h_smooth_max, h_smooth_max_up)
        X_shift = np.linspace(0, Lbox, X_num+1)
        Y_shift = np.linspace(0, Lbox, Y_num+1)
        LC_origin = np.zeros([(X_num)*(Y_num),3])
        for i in range(X_num):
            for j in range(Y_num):
                LC_origin[i*Y_num+j, 0] = X_shift[i] + X_Bound_shift
                LC_origin[i*Y_num+j, 1] = Y_shift[j] + Y_Bound_shift
                LC_origin[i*Y_num+j, 2] = Z_Bound_shift
                # 指定查询范围的边界坐标
                #xmin, xmax = min(sphpos[:, 0]), max(sphpos[:, 0])
                #ymin, ymax = min(sphpos[:, 1]), max(sphpos[:, 1])
        if np.sign(o)  > 0:
            imin, imax = LC_origin[i*Y_num+j, random_num_0_2 ]%Lbox, (LC_origin[i*Y_num+j, 2] + overlap_range*np.sign(o))%Lbox
        if np.sign(o)  < 0:
            imax, imin = LC_origin[i*Y_num+j, random_num_0_2 ]%Lbox, (LC_origin[i*Y_num+j,2] + overlap_range*np.sign(o))%Lbox
        # 找到所有满足条件的粒子的索引
        print("imax, imin = ", imax, imin)
        sys.stdout.flush()
        if rank == 0: 
            print( "LC_length_total1: ", LC_length_total,  "LC_length1",  LC_length)
            sys.stdout.flush()
            print("random_num_0_2:", random_num_0_2)
            sys.stdout.flush()
            print("imin:", imin)
            sys.stdout.flush()
            print("imax:", imax)
            sys.stdout.flush()
            print("sphpos.shape:", sphpos.shape)
            sys.stdout.flush()

        if imax >= imin:
            selected_indices = (sphpos[:, 2] >= imin) & (sphpos[:, 2] <= imax)
            selected_indices_up = (sphpos_up[:, 2] >= imin) & (sphpos_up[:, 2] <= imax)
        else:
            selected_indices = (sphpos[:, 2] >= imin) | (sphpos[:, 2] <= imax)
            selected_indices_up = (sphpos_up[:, 2] >= imin) | (sphpos_up[:, 2] <= imax)

        indices_low = safe_query_ball_point(kdtree_low, sphpos[selected_indices])
        indices_up = safe_query_ball_point(kdtree_up, sphpos_up[selected_indices_up])
        indices_low = [item for sublist in indices_low for item in sublist]
        indices_up = [item for sublist in indices_up for item in sublist]

        # 不重叠部分处理
        if imax >= imin:
            rest_indices_up = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, 2] > imax) | (sphpos_up[:, 2] < imin)])
        else:
            rest_indices_up1 = safe_query_ball_point(kdtree_up, sphpos_up[sphpos_up[:, 2] <= imin])
            rest_indices_up2 = safe_query_ball_point(kdtree_up, sphpos_up[sphpos_up[:, 2] >= imax])
            rest_indices_up = [item for sublist in rest_indices_up1 for item in sublist] + [item for sublist in rest_indices_up2 for item in sublist]

        rest_indices_up = [item for sublist in rest_indices_up for item in sublist]

        weight_up = (imax - sphpos_up.T[2][indices_up]) / overlap_range if indices_up else []
        weight_low = 1.0 - (imax - sphpos.T[2][indices_low]) / overlap_range if indices_low else []

        sphpos_joint = np.concatenate((
            sphpos[indices_low],
            sphpos_up[indices_up],
            sphpos_up[rest_indices_up]
        ), axis=0)
        
        SPHmass_cgs_joint = np.concatenate((
            SPHmass_cgs[indices_low] * weight_low,
            SPHmass_cgs_up[indices_up] * weight_up,
            SPHmass_cgs_up[rest_indices_up]
        ), axis=0)

        SPHrho_joint = np.concatenate((
            SPHrho[indices_low] * weight_low,
            SPHrho_up[indices_up] * weight_up,
            SPHrho_up[rest_indices_up]
        ), axis=0)
        
        f_e_joint = np.concatenate((
            f_e[indices_low],
            f_e_up[indices_up],
            f_e_up[rest_indices_up]
        ), axis=0)
        
        Smoothlen_joint = np.concatenate((
            Smoothlen[indices_low],
            Smoothlen_up[indices_up],
            Smoothlen_up[rest_indices_up]
        ), axis=0)
        del sphpos, sphpos_up,smoothlen, Smoothlen_up, SPHmass_cgs, SPHmass_cgs_up, SPHrho, SPHrho_up, f_e, f_e_up
        gc.collect()
        print(f"Rank: {rank}: finish joint")
        sys.stdout.flush()
        total, used, free = get_free_memory()
        build_block_kdtrees_parallel(
            sphpos=sphpos_joint*h,
            SPHmass_cgs=SPHmass_cgs_joint,
            f_e=f_e_joint,
            Smoothlen=Smoothlen_joint*h,
            block_size=block_size,
            box_size=Boxsize,
            h_smooth_max=h_smooth_max*h,
            output_dir=temporary_path,
            n_jobs=num_threads,
            block_type="joint"
        )   
        comm.Barrier()
        print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
        sys.stdout.flush()
        LC_shifted = np.array([Bin_centers_pos+x for x in LC_origin])
        # Apply periodic boundary conditions to the x and y coordinates
        LC_shifted[:, :, 0] %= Lbox
        LC_shifted[:, :, 1] %= Lbox
        LC_shifted[:, :, 2] %= Lbox
        if ii == 0:
            LC_1000_1 = LC_shifted
        # Apply wrap-around for x and y coordinates that are less than 0
        LC_shifted[:, :, 0] += Lbox * (LC_shifted[:, :, 0] < 0)
        LC_shifted[:, :, 1] += Lbox * (LC_shifted[:, :, 1] < 0)
        LC_shifted[:, :, 2] += Lbox * (LC_shifted[:, :, 2] < 0)

        #################### 大尺度结构#################
        z_list = np.array([output1 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #redshift
        a_list = np.array([output2 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #scale factor
        dz = np.zeros(len(z_list))
        dz =  z_list[1:] - z_list[:-1]
        z_list_tot.append(z_list)
        a_list_tot.append(a_list)
        dz_tot.append(z_list[1:] - z_list[:-1])

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()

        total_tasks = LC_num
        #tasks_per_process = total_tasks // work_size
        #start_task = rank * tasks_per_process
        #if rank == work_size - 1:  # Last rank
        #    end_task = total_tasks
        #else:
        #    end_task = start_task + tasks_per_process
        #results = []

        # 分配任务给每个进程
        #for task in range(start_task, end_task):
        #    k = task // n_bins
        #    i = task % n_bins
        #    result = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos_joint, h_smooth_max, Lbox, SPHmass_cgs, f_e_joint, mp, Smoothlen_joint)
        #    results.append(result)
        # 汇总所有结果
        #all_results = comm.gather(results, root=0)
        #comm.Barrier()
        tasks_per_process = LC_num // work_size
        print(f"Main: LC_num = {LC_num}, work_size = {work_size}, tasks_per_process = {tasks_per_process}")
        start_task = rank * tasks_per_process
        end_task = start_task + tasks_per_process if rank != work_size - 1 else LC_num

        print(f"rank {rank}: start_task, end_task: {start_task}, {end_task}")
        sys.stdout.flush()

        # Assume other necessary variables like LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen are already defined

        # Process tasks
        #all_results = process_function(rank, start_task, end_task, n_bins, LC_shifted, sphpos_joint, h_smooth_max, Lbox, SPHmass_cgs_joint, f_e_joint, mp, Smoothlen_joint, num_threads)
        all_results = process_function(
            rank=rank,
            start_task=start_task,
            end_task=end_task,
            n_bins=n_bins,
            LC_shifted=LC_shifted,
            block_info_dir=temporary_path,  # 更新为 block_info 文件所在的目录路径
            h_smooth_max=h_smooth_max,
            mp=mp,
            num_threads=num_threads,
            block_size=block_size,
            box_size=Lbox,
            h = h,
            block_type="joint"  # 或 "joint"，根据计算区域的需求设置
        )
        # Collect results from all processes
        print(f"rank: {rank}: Root: gather start.")
        sys.stdout.flush()
        gathered_results = comm.gather(all_results, root=0)
        print(f"rank: {rank}: Root: gather completed.")
        sys.stdout.flush()

        if rank == 0:  # 主进程
            gathered_results = [result for result in gathered_results if result is not None]
            print(f"gathered_results:{gathered_results}")
            sys.stdout.flush()
            ne_LC_shifted = np.zeros((LC_num, n_bins))
            idx = 0  # 追踪当前处理的k
            for proc_results in gathered_results:  # 对于每个进程的结果
                for LC_results in proc_results:  # 对于每个LC的结果
                    for i in range(n_bins):
                        ne_LC_shifted[idx][i] = LC_results[i]
                    idx += 1
            #flattened_results = [item for sublist in all_results for item in sublist if sublist is not None]
            #ne_LC_shifted = np.zeros((LC_num, n_bins))
            #for task, result in enumerate(flattened_results):
                #k = task // n_bins
                #i = task % n_bins
                #ne_LC_shifted[k][i] = result
            # 针对ne_LC_shifted的后处理
            for i in range(LC_num):
                for j in range(DM_IGM_num-1):
                    if len(DM_IGM_LC_tot) == 0:
                        DM_IGM_LC[i][0] = c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                    else:
                        DM_IGM_LC[i][0] = DM_IGM_LC_tot[len(DM_IGM_LC_tot)-1][i][-1] +  c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                    DM_IGM_LC[i][j+1] = DM_IGM_LC[i][j] + c/H_0*ne_LC_shifted[i][j+1]*(1+z_list[j+1])*dz[j+1]/np.sqrt(Omega_0*(1+z_list[j+1])**3+Omega_Lambda)*1e6

            ne_LC_shifted_tot.append(copy.copy(ne_LC_shifted))
            DM_IGM_LC_tot.append(copy.copy(DM_IGM_LC))
            total, used, free = get_free_memory()
            print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
            sys.stdout.flush()
        X_Bound_shift += L/(m*(random_num_0_2 != 0) + np.sign(m)*(random_num_0_2 == 0))
        Y_Bound_shift += L/(n*(random_num_0_2 != 1) + np.sign(n)*(random_num_0_2 == 1))
        Z_Bound_shift += L/(o*(random_num_0_2 != 2) + np.sign(o)*(random_num_0_2 == 2))
        if rank == 0 or rank == 1: 
            print("m,n,o, LOS = ", m, n, o, LOS)
            sys.stdout.flush()
            print("z_low: ", z_low, "z_up: ", z_up, "z_temp: ", z_temp)
            sys.stdout.flush()
            print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total, "LC_length",  LC_length)
            sys.stdout.flush()
            print("Before update: LC_length_total =", LC_length_total)
            sys.stdout.flush()
            print("LC_length =", LC_length)
            sys.stdout.flush()
        LC_length_total +=  LC_length
        if rank == 0 or rank == 1: 
            print("After update: LC_length_total =", LC_length_total)
            print("LC_length =", LC_length)
            sys.stdout.flush()
        D_C_up = comoving_distance(z_up)
        D_C = comoving_distance(z_temp)
        if rank == 0 or rank == 1: 
            print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total,  "LC_length: ", LC_length)
            sys.stdout.flush()
        z_temp,_ = find_redshift_and_scale_factor(LC_length_total)
        z_temp = comm.bcast(z_temp if rank == 0 else None, root=0)
        D_C = comoving_distance(z_temp)
        sys.stdout.flush()
        z_temp_tot.append(z_temp)
        if rank == 0 or rank == 1: 
            print('#######################')
            #print("Bound = ", X_Bound_shift,Y_Bound_shift,Z_Bound_shift )
            #print("m,n,o = ", m,n,o)
            #print("u3 = ", u3)
            print("random_0_2", random_num_0_2)
            print("z_low: ", z_low, "z_up: ", z_up, "z_temp_update: ", z_temp)
            print("D_C_up: ", D_C_up, "DC_update: ", D_C , "LC_length_total_update: ", LC_length_total )
            sys.stdout.flush()  
        #print("ne_LC_shifted", ne_LC_shifted)
        #print("ne = ", ne_LC_shifted)
        #print("LC_shifted = ", LC_shifted)
    # print(" ne_LC_shifted_tot =",  ne_LC_shifted_tot)
        index_z += 1
        total, used, free = get_free_memory()
        print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
        sys.stdout.flush()
    if (z_temp >= z_max):
        print("break")
        sys.stdout.flush()
        Box_load_num = ii
        break
comm.Barrier()
end_time = time.time()  # 记录程序结束时间
run_time = end_time - start_time  # 计算程序运行时间，单位为秒
#del data
print(f"rank {rank} Finish the DM_IGM calucalte part")
print(f"程序总运行时间为：{run_time/3600:.2f}小时 ")
sys.stdout.flush()
print("#################################################")
print("Start storing results")
if rank == 0:     
    ne_LC_shifted_tot_stack = np.stack(ne_LC_shifted_tot)
    DM_IGM_LC_tot_stack = np.stack(DM_IGM_LC_tot)
    z_list_tot_a = np.array(z_list_tot)
    a_list_tot_a = np.array(a_list_tot)
    Box_num = ne_LC_shifted_tot_stack.shape[0]
    Bin_centers_shifted_tot_a = np.array(Bin_centers_shifted_tot)
    dz_tot_a = np.array(dz_tot)
    print(f"np.shape(Bin_centers_shifted_tot): {np.shape(Bin_centers_shifted_tot)}")
    sys.stdout.flush()
    print(f"ne_LC_shifted_tot_stack: {ne_LC_shifted_tot_stack}")
    sys.stdout.flush()
    print(f"DM_IGM_LC_tot_stack: {DM_IGM_LC_tot_stack}")
    sys.stdout.flush()
    print(f"z_list_tot_a: {z_list_tot_a}")
    sys.stdout.flush()
    #filename = '/sqfs/work/hp230089/z6b340/results/DM_calculate_2_skip_LC_num_500Mpc_900.hdf5'
    filename = '/sqfs/work/hp230089/z6b340/results/DM_calculate_2_skip_LC_num_100Mpc_900_nostoring_tot.hdf5'
    if os.path.exists(filename):
        os.remove(filename)
    f = h5py.File(filename, "w")
    # 在文件中创建数据集、组等等
    f.create_dataset('Distance', (Box_num, n_bins), data = Bin_centers_shifted_tot_a)
    f.create_dataset('Redshift', (Box_num, n_bins+1), data = z_list_tot_a)
    f.create_dataset('dz', (Box_num, n_bins), data = dz_tot_a)
    f.create_dataset('Scale_factor', (Box_num, n_bins+1), data = a_list_tot_a)
    x_bound_dset = f.create_dataset('X_Bound_shift', data=X_Bound_shift)
    y_bound_dset = f.create_dataset('Y_Bound_shift', data=Y_Bound_shift)
    z_bound_dset = f.create_dataset('Z_Bound_shift', data=Z_Bound_shift)    
    # 给数据集添加属性
    x_bound_dset.attrs['description'] = 'Shift in X boundary'
    y_bound_dset.attrs['description'] = 'Shift in Y boundary'
    z_bound_dset.attrs['description'] = 'Shift in Z boundary'
    #f.create_dataset('ne_HG', (nlos, n_bins), data = n_e_arr1)
    #f.create_dataset('DM_HG', (nlos, n_bins), data = DM_HG)
    dset = f.create_dataset('ne_IGM', (Box_num, LC_num, n_bins), data = ne_LC_shifted_tot_stack)
    #dset = f.create_dataset('ne_IGM_Ion', (Box_num, LC_num, n_bins), data = ne_LC_Ion_shifted_tot_stack )
    # 给数据集添加一个属性
    dset.attrs['Light_cone_number'] = str(LC_num)
    dset.attrs['Box_number'] = str(Box_num)
    #dset.attrs['LOS_bins'] = str(n_bins)
    dset1 = f.create_dataset('DM_IGM', (Box_num, LC_num, n_bins), data = DM_IGM_LC_tot_stack)
    dset1.attrs['Light_cone_number'] = str(LC_num)
    dset1.attrs['Box_number'] = str(Box_num)
    #dset1.attrs['LOS_bins'] = str(n_bins)
    for i in range(Box_num):
        if i >= len(scaling):  # 如果超出 scaling 的范围，停止循环
            print(f"Skipping Box {i}, as it is out of range.")
            break
        f.create_dataset(f'a_scaling_Box{i}' , data = scaling[i]["a"])
        f.create_dataset(f'h_scaling_Box{i}' , data = scaling[i]["h"])
    f.close()
    end_time = time.time()  # 记录程序结束时间
    run_time = end_time - start_time  # 计算程序运行时间，单位为秒
    print(f"程序总运行时间为：{run_time/3600:.2f}小时 ")
print("Fnished all")
sys.stdout.flush()

