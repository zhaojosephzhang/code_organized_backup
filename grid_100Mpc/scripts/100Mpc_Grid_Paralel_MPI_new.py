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
from joblib import Parallel, delayed, parallel_backend
from mpi4py import MPI
import multiprocessing
from multiprocessing import Array, Pool
from tqdm import tqdm
import psutil
from joblib import Parallel, delayed
import shutil
import uuid  # 生成唯一ID
import gc
from numba import njit
from tqdm_joblib import tqdm_joblib
import traceback  # 导入追踪库以便打印详细的错误栈
import logging
#print(H_mass_frac, He_mass_frac)
f_IGM =  0.65
directory_path = "/sqfs/work/hp230089/z6b340/results/"
temp_folder = directory_path + "temp_folder"
# 检查目录是否存在，如果不存在则创建
if not os.path.exists(temp_folder):
    os.makedirs(temp_folder)
    print(f"Directory {temp_folder} created.")
    sys.stdout.flush()
else:
    print(f"Directory {temp_folder} already exists.")
    sys.stdout.flush()
warnings.simplefilter('always', RuntimeWarning)
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
#########
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
mp = m_p.to(u.g).value
def load_and_sum(temp_file, queue):
    if os.path.exists(temp_file):
        data = np.load(temp_file)
        queue.put(data)
    else:
        print(f"File {temp_file} not found. Skipping.")
        
def memory_monitor():
    mem = psutil.virtual_memory()
    # 使用内存比例 (used memory ratio)
    used_memory_percentage = mem.percent
    # 可用内存比例 (available memory ratio)
    available_memory_percentage = 100 - used_memory_percentage
    
    print(f"Memory Used: {used_memory_percentage}% | Memory Available: {available_memory_percentage}%")
    sys.stdout.flush()
from numpy import pi, sqrt, exp


def clean_up_temp_folder(temp_folder):
    """清理临时文件夹"""
    if os.path.exists(temp_folder):
        try:
            shutil.rmtree(temp_folder)
            print(f"Temporary folder {temp_folder} has been cleaned up.")
        except Exception as e:
            print(f"Failed to clean up temporary folder: {temp_folder}. Error: {e}")
    else:
        print(f"Temporary folder {temp_folder} does not exist.")

##############M6 numba 加速
@njit
def M6(r, r0, h, D):
    ########## D = dimension #######
    ########## h = smoothing length ########
    d = np.sqrt((r - r0)**2)  # 计算距离
    q = d / h  # 距离归一化

    # 使用 tuple 替代 np.array
    sigma = (1.0 / 120 * 3, 7.0 / (478.0 * np.pi) * 3**2, 1.0 / (120 * np.pi) * 3**3)

    # 判断条件并计算权重 w
    if 0 <= q < 1.0 / 3:
        w = 3**5 * (1.0 - q)**5 - 6 * 3**5 * (2.0 / 3 - q)**5 + 15 * 3**5 * (1.0 / 3 - q)**5
    elif 1.0 / 3 <= q < 2.0 / 3:
        w = 3**5 * (1.0 - q)**5 - 6 * 3**5 * (2.0 / 3 - q)**5
    elif 2.0 / 3 <= q < 1.0:
        w = 3**5 * (1.0 - q)**5
    else:
        w = 0.0

    # 使用固定长度的 sigma tuple
    W = h**(-D) * sigma[D - 1] * w
    return W

def M6(r,r0, h, D):
    #import numpy as np
    #from numpy import pi, sqrt, exp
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
    grid_density = np.ndarray(shape, dtype=np.float32, buffer=existing_shm.buf)
    shared_grid_density_lock = lock


def weighted_density_contribution(pos, h, sphmass, f_e, grid_density, grid_size, Lbox, index, start_time, particle_num):
    """Compute the weighted density contribution of a particle to the grid"""
    grid_min = np.int32(np.floor((pos - h) / grid_size))
    grid_max = np.int32(np.ceil((pos + h) / grid_size))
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



##########################numba 加速
#@njit
def weighted_density_contribution(pos, h, sphmass, f_e, grid_size, Lbox):
    grid_min = np.floor((pos - h) / grid_size).astype(np.int32)
    grid_max = np.ceil((pos + h) / grid_size).astype(np.int32)

    MpcTocm = 3.08567758 * 10**24
    grid_dim = int(Lbox // grid_size)
    local_grid_density = np.zeros((grid_dim, grid_dim, grid_dim), dtype=np.float32)
    cell_volume = grid_size**3 * MpcTocm**3
    total_weight = 0
    weight_contributions = []

    for i in range(grid_min[0], grid_max[0] + 1):
        for j in range(grid_min[1], grid_max[1] + 1):
            for k in range(grid_min[2], grid_max[2] + 1):
                grid_center = ((i * grid_size) + grid_size / 2,
                               (j * grid_size) + grid_size / 2,
                               (k * grid_size) + grid_size / 2)
                grid_center = (grid_center[0] % Lbox, grid_center[1] % Lbox, grid_center[2] % Lbox)

                # 手动计算欧几里得距离，替换 np.linalg.norm
                distance = np.sqrt(((grid_center[0] - pos[0] + Lbox / 2) % Lbox - Lbox / 2)**2 +
                                   ((grid_center[1] - pos[1] + Lbox / 2) % Lbox - Lbox / 2)**2 +
                                   ((grid_center[2] - pos[2] + Lbox / 2) % Lbox - Lbox / 2)**2)

                weight = M6(distance * MpcTocm, 0, h * MpcTocm, 3)
                if weight > 0:
                    total_weight += weight
                    weight_contributions.append((i, j, k, weight))
                    if np.random.rand() < 0.1:
                        print(f"Particle at {pos} contributes to grid cell ({i}, {j}, {k}) with weight {weight}")
                        sys.stdout.flush()

    if total_weight == 0:
        nearest_grid = np.int32(np.round(pos / grid_size))
        nearest_grid = np.mod(nearest_grid, Lbox)
        mass_contribution = sphmass * f_e / mp / cell_volume
        local_grid_density[nearest_grid[0] % local_grid_density.shape[0],
                           nearest_grid[1] % local_grid_density.shape[1],
                           nearest_grid[2] % local_grid_density.shape[2]] += mass_contribution
    else:
        for i, j, k, weight in weight_contributions:
            normalized_weight = weight / total_weight
            mass_contribution = sphmass * f_e * normalized_weight / mp / cell_volume
            local_grid_density[i % local_grid_density.shape[0],
                               j % local_grid_density.shape[1],
                               k % local_grid_density.shape[2]] += mass_contribution

    return local_grid_density


def weighted_density_contribution(pos, h, sphmass, f_e, grid_size, Lbox):
    grid_min = np.floor((pos - h) / grid_size).astype(np.int32)
    grid_max = np.ceil((pos + h) / grid_size).astype(np.int32)
    MpcTocm = 3.08567758*10**24
    local_grid_density = np.zeros((int(np.round(Lbox / grid_size)), int(np.round(Lbox / grid_size)), int(np.round(Lbox / grid_size))), dtype=np.float32)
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


##################Block weight contibution
def weighted_density_contribution_block(pos, h, sphmass, f_e, grid_size, block_min, block_max, block_size, Lbox):
    # 定义局部块的网格大小为 50x50x50
    local_grid_density = np.zeros((block_size, block_size, block_size), dtype=np.float32)
    
    MpcTocm = 3.08567758 * 10**24
    cell_volume = grid_size**3 * MpcTocm**3
    
    # 计算延展边界内的最小和最大网格单元
    grid_min = np.floor((pos - h) / grid_size).astype(np.int32)
    grid_max = np.ceil((pos + h) / grid_size).astype(np.int32)
    
    # 调试信息：打印粒子的初始坐标和延展的网格范围
    #print(f"Particle pos: {pos}, h: {h}")
    #print(f"Grid min: {grid_min}, Grid max: {grid_max}")
    sys.stdout.flush()      

    # 确保延展后的边界不会超出整个模拟的边界
    grid_min = np.maximum(grid_min, np.floor(block_min / grid_size).astype(np.int32))
    grid_max = np.minimum(grid_max, np.ceil(block_max / grid_size).astype(np.int32))
    
    total_weight = 0
    weight_contributions = []
    output_probability = 0.00001  # 10% 的概率输出
    for i in range(grid_min[0], grid_max[0] + 1):
        for j in range(grid_min[1], grid_max[1] + 1):
            for k in range(grid_min[2], grid_max[2] + 1):
                # 计算每个网格中心的坐标
                grid_center = np.array([i, j, k]) * grid_size + grid_size / 2
                grid_center = np.mod(grid_center, Lbox)  # 处理周期性边界
                
                # 计算粒子到网格中心的距离
                distance = np.linalg.norm(np.mod(grid_center - pos + Lbox / 2, Lbox) - Lbox / 2)
                weight = M6(distance * MpcTocm, 0, h * MpcTocm, 3)

                if weight > 0:
                    total_weight += weight
                    weight_contributions.append((i, j, k, weight))
                    if random.random() < output_probability:
                        print(f"Distance to grid_center {grid_center}: {distance}, Weight: {weight}")    
                        sys.stdout.flush()
    # 分配粒子的质量贡献
    distributed_mass = 0
    if total_weight == 0:
        nearest_grid = np.round(pos / grid_size).astype(int)
        nearest_grid = np.mod(nearest_grid, Lbox)
        mass_contribution = sphmass * f_e / mp / cell_volume
        
        # 确保粒子贡献的网格单元在局部块的范围内
        if (nearest_grid[0] >= block_min[0] / grid_size and nearest_grid[0] < block_max[0] / grid_size and
            nearest_grid[1] >= block_min[1] / grid_size and nearest_grid[1] < block_max[1] / grid_size and
            nearest_grid[2] >= block_min[2] / grid_size and nearest_grid[2] < block_max[2] / grid_size):
            local_grid_density[
                nearest_grid[0] - int(block_min[0] / grid_size),
                nearest_grid[1] - int(block_min[1] / grid_size),
                nearest_grid[2] - int(block_min[2] / grid_size)
            ] += mass_contribution
        
        distributed_mass += mass_contribution
    else:
        for i, j, k, weight in weight_contributions:
            normalized_weight = weight / total_weight
            mass_contribution = sphmass * f_e * normalized_weight / mp / cell_volume

            # 调试信息：打印质量贡献和网格坐标
            #print(f"Grid ({i}, {j}, {k}) receives mass contribution: {mass_contribution}")
            #sys.stdout.flush()
            # 确保当前贡献的网格单元在局部块的范围内
            if (i >= block_min[0] / grid_size and i < block_max[0] / grid_size and
                j >= block_min[1] / grid_size and j < block_max[1] / grid_size and
                k >= block_min[2] / grid_size and k < block_max[2] / grid_size):
                local_grid_density[
                    i - int(block_min[0] / grid_size),
                    j - int(block_min[1] / grid_size),
                    k - int(block_min[2] / grid_size)
                ] += mass_contribution
            
            distributed_mass += mass_contribution

    # 调试信息：在返回之前打印local_grid_density的非零值数量
    nonzero_count = np.count_nonzero(local_grid_density)
    #print(f"Block processed. Non-zero grid cells: {nonzero_count}")
    #sys.stdout.flush()
    
    return local_grid_density


#@njit
def process_single_particle(index, sphpos, smoothlen, sphmass_cgs, f_e, grid_size, Lbox):
    return weighted_density_contribution(
        sphpos[index], smoothlen[index], sphmass_cgs[index], f_e[index],
        grid_size, Lbox
    )



def map_particle_to_block(particle_contrib, block_min, block_max, block_size):
    """
    将粒子的贡献映射到块的局部网格。
    
    参数:
    - particle_contrib: 粒子对全局网格的贡献 (整个粒子贡献)
    - block_min: 当前块的最小边界 (三维数组，表示块的起始坐标)
    - block_max: 当前块的最大边界 (三维数组，表示块的结束坐标)
    - block_size: 当前块的大小 (整数)

    返回:
    - block_contrib: 粒子对局部块的贡献 (局部网格)
    """
    # 获取粒子贡献的全局网格坐标范围
    global_grid_size = particle_contrib.shape

    # 创建一个空的块贡献数组，大小与 block_size 一致
    block_contrib = np.zeros((block_size, block_size, block_size), dtype=np.float32)

    # 遍历全局贡献，将位于当前块内的贡献映射到块内网格
    for i in range(global_grid_size[0]):
        for j in range(global_grid_size[1]):
            for k in range(global_grid_size[2]):
                # 计算全局网格中的粒子贡献坐标
                particle_pos = np.array([i, j, k])

                # 判断该粒子是否在当前块的范围内
                if np.all(particle_pos >= block_min) and np.all(particle_pos < block_max):
                    # 计算相对块的局部坐标
                    local_pos = np.int64(np.floor((particle_pos - block_min) / (block_max - block_min) * block_size))

                    # 将粒子的贡献映射到局部块
                    block_contrib[local_pos[0], local_pos[1], local_pos[2]] += particle_contrib[i, j, k]

    return block_contrib


def process_block(block_idx, total_blocks, temp_folder, num_cores, grid_size, block_size, Lbox):
    if block_idx % 5 == 0:  # 每隔100个block打印一次
        print(f"Rank {rank} entered process_block with block_idx = {block_idx}")
        sys.stdout.flush()
    # 加载临时文件
    temp_file = f"{temp_folder}/block_{block_idx}.npz"
    if not os.path.exists(temp_file):
        print(f"Block {block_idx} does not exist.")
        return np.zeros((block_size, block_size, block_size), dtype=np.float32)

        # 加载块数据
    # Load block data
    try:
        block_data = np.load(temp_file)
        sphpos_block = block_data['sphpos']
        smoothlen_block = block_data['smoothlen']
        sphmass_cgs_block = block_data['sphmass_cgs']
        f_e_block = block_data['f_e']
        # 检查是否有空数组
        if sphpos_block.size == 0 or smoothlen_block.size == 0 or sphmass_cgs_block.size == 0 or f_e_block.size == 0:
            print(f"Rank {rank} - Block {block_idx} contains empty data, skipping.")
            sys.stdout.flush()
            return np.zeros((block_size, block_size, block_size), dtype=np.float32)
        # Check shapes of loaded data
        #print(f"sphpos_block shape: {sphpos_block.shape}")
        #print(f"smoothlen_block shape: {smoothlen_block.shape}")
        #print(f"sphmass_cgs_block shape: {sphmass_cgs_block.shape}")
        #print(f"f_e_block shape: {f_e_block.shape}")
    except Exception as e:
        print(f"Error occurred while loading or printing block data: {e}")
        sys.stdout.flush()
        return np.zeros((block_size, block_size, block_size), dtype=np.float32)
    # 计算 block_min 和 block_max
    num_blocks_per_axis = int(Lbox // (block_size * grid_size))  # 计算每个轴上的block数量
    z = block_idx % num_blocks_per_axis
    y = (block_idx // num_blocks_per_axis) % num_blocks_per_axis
    x = (block_idx // (num_blocks_per_axis ** 2)) % num_blocks_per_axis

    block_min = np.array([x, y, z]) * block_size * grid_size
    block_max = block_min + block_size * grid_size

    # 防止 block_min 和 block_max 超出 [0, Lbox] 的范围
    block_min = np.clip(block_min, 0, Lbox)
    block_max = np.clip(block_max, 0, Lbox)

    # 初始化局部 density grid
    local_density = np.zeros((block_size, block_size, block_size), dtype=np.float32)
    #if rank == 0:
        # 检查每个元素是否为三维数组
        #for i, block in enumerate(sphpos_block):
    #    if isinstance(block, np.ndarray) and block.ndim == 3:
    #        print(f"sphpos_block[{i}] is a 3D array with shape {block.shape}")
    #    else:
    #        print(f"Error: sphpos_block[{i}] is not a 3D array, it is {block.ndim}-dimensional with shape {block.shape if isinstance(block, np.ndarray) else 'not an array'}")
    # 在并行处理粒子时使用 tqdm 追踪进度
    # 仅在 rank 0 上显示进度条
    #if rank == 0 or rank == 4 or rank == 7 or rank == 9:
    if rank != 10:
        with tqdm(total=len(sphpos_block), desc=f"rank {rank} Processing block {block_idx}/{total_blocks}") as pbar:
            with tqdm_joblib(pbar):  # 使用 tqdm_joblib 确保每次任务完成时更新
                results = Parallel(n_jobs=num_cores)(
                    delayed(weighted_density_contribution_block)(
                        sphpos_block[i], smoothlen_block[i], sphmass_cgs_block[i], f_e_block[i],
                        grid_size, block_min, block_max, block_size, Lbox
                    ) for i in range(len(sphpos_block))
                )
                
            # 合并计算结果
            for result in results:
                if result is not None:
                    local_density += result
    else:
        # 其他进程不使用进度条
        results = Parallel(n_jobs=num_cores)(
            delayed(weighted_density_contribution_block)(
                sphpos_block[i], smoothlen_block[i], sphmass_cgs_block[i], f_e_block[i],
                grid_size, block_min, block_max, block_size, Lbox
            ) for i in range(len(sphpos_block))
        )
        
        # 合并计算结果
        for result in results:
            if result is not None:
                local_density += result
###############################
    # 清理内存
    del sphpos_block, smoothlen_block, sphmass_cgs_block, f_e_block
    gc.collect()
    nonzero_count = np.count_nonzero(local_density)
    print(f"Rank {rank} - Finished block_idx {block_idx}, max density = {np.max(local_density)}, non-zero entries = {nonzero_count}")
    sys.stdout.flush()
    return local_density


def mpi_classify_and_save_particles(sphpos, smoothlen, sphmass_cgs, f_e, extended_block_min_list, extended_block_max_list, num_blocks, block_size, grid_size, Lbox, temp_folder, num_cores):

    # 每个进程负责处理部分粒子
    particle_num = len(sphpos)
    particles_per_rank = particle_num // size
    start = rank * particles_per_rank
    end = (rank + 1) * particles_per_rank if rank != size - 1 else particle_num

    local_sphpos = sphpos[start:end]
    local_smoothlen = smoothlen[start:end]
    local_sphmass_cgs = sphmass_cgs[start:end]
    local_f_e = f_e[start:end]

    particle_block_map = {block_idx: [] for block_idx in range(num_blocks ** 3)}

    if rank == 0:
        print(f"Rank {rank} starting particle filtering")
        memory_monitor()
        sys.stdout.flush()

    def classify_particle(particle_pos, extended_block_min_list, extended_block_max_list, num_blocks, block_size, grid_size, Lbox):
        result = []
        for block_idx, (extended_block_min, extended_block_max) in enumerate(zip(extended_block_min_list, extended_block_max_list)):
            if np.any(extended_block_min > extended_block_max):
                mask1 = np.all((particle_pos >= extended_block_min) & (particle_pos < Lbox), axis=-1)
                mask2 = np.all((particle_pos >= 0) & (particle_pos < extended_block_max), axis=-1)
                in_block_mask = mask1 | mask2
            else:
                in_block_mask = np.all((particle_pos >= extended_block_min) & (particle_pos < extended_block_max), axis=-1)
            
            if in_block_mask:
                block_index_x = int(particle_pos[0] // (block_size * grid_size))
                block_index_y = int(particle_pos[1] // (block_size * grid_size))
                block_index_z = int(particle_pos[2] // (block_size * grid_size))

                # 检查块索引是否正确
                if block_index_x >= num_blocks or block_index_y >= num_blocks or block_index_z >= num_blocks:
                    print(f"Invalid block index: {block_index_x}, {block_index_y}, {block_index_z}")
                    sys.stdout.flush()
                    continue

                # 这里需要计算 block_idx
                block_idx = block_index_x * num_blocks ** 2 + block_index_y * num_blocks + block_index_z
                #print(f"Particle {particle_pos} assigned to block {block_idx}")
                result.append(block_idx)

        return result

    # 并行处理本地数据
    update_interval = 1000  # 每处理1000个粒子更新一次
    local_particle_block_map = {block_idx: [] for block_idx in range(num_blocks ** 3)}
    print(f"local_particle_block_map_key: {local_particle_block_map.keys()}")
    sys.stdout.flush()
    with tqdm(total=len(local_sphpos), desc=f"Rank {rank} Processing particles") as progress_bar:
        for i in range(0, len(local_sphpos), update_interval):
            end_range = min(i + update_interval, len(local_sphpos))  
            results = Parallel(n_jobs=num_cores)(
                delayed(classify_particle)(
                    np.mod(local_sphpos[j], Lbox), 
                    extended_block_min_list, 
                    extended_block_max_list, 
                    num_blocks, 
                    block_size, 
                    grid_size, 
                    Lbox
                ) for j in range(i, end_range)
            )

            # 将分类结果保存到 local_particle_block_map
            for j, block_indices in enumerate(results):
                for block_idx in block_indices:
                    if block_idx not in local_particle_block_map:
                        print(f"Warning: block_idx {block_idx} not in local_particle_block_map, particle_pos: {sphpos[j + i]}")
                        continue
                    local_particle_block_map[block_idx].append(j + i)
            # 更新进度条
            progress_bar.update(end_range - i)  # 确保在每个并行批次后更新进度条
    sys.stdout.flush()
    reached_ranks = comm.gather(rank, root=0)
    if rank == 0:
        print(f"Ranks that reached classifier barrier: {reached_ranks}")
    sys.stdout.flush()
    comm.Barrier()
    # 每个进程存储其处理的块数据
    print(f"Rank {rank}, local_particle_block_map has {len(local_particle_block_map)}.")
    sys.stdout.flush()
    for block_idx in local_particle_block_map:
        if len(local_particle_block_map[block_idx]) == 0:
            #print(f"Rank {rank}, block {block_idx} has no particles assigned.")
            continue

        sphpos_block = local_sphpos[local_particle_block_map[block_idx]]
        smoothlen_block = local_smoothlen[local_particle_block_map[block_idx]]
        sphmass_cgs_block = local_sphmass_cgs[local_particle_block_map[block_idx]]
        f_e_block = local_f_e[local_particle_block_map[block_idx]]
        # 将数据保存为临时文件
        temp_file = f"{temp_folder}/block_{block_idx}_{rank}.npz"
        np.savez(temp_file, sphpos=sphpos_block, smoothlen=smoothlen_block, sphmass_cgs=sphmass_cgs_block, f_e=f_e_block)
    reached_ranks = comm.gather(rank, root=0)
    if rank == 0:
        print(f"Ranks that reached save barrier: {reached_ranks}")
    sys.stdout.flush()
    comm.Barrier()
    # 删除大数组释放内存
    del local_sphpos, local_smoothlen, local_sphmass_cgs, local_f_e
    gc.collect()

    if rank == 0:
        for block_idx in local_particle_block_map:
            combined_sphpos, combined_smoothlen, combined_sphmass_cgs, combined_f_e = [], [], [], []
            #遍历所有rank的文件合并
            for r in range(size):
                temp_file = f"{temp_folder}/block_{block_idx}_{r}.npz"
                if os.path.exists(temp_file):
                    data = np.load(temp_file)
                    combined_sphpos.append(data['sphpos'])
                    combined_smoothlen.append(data['smoothlen'])
                    combined_sphmass_cgs.append(data['sphmass_cgs'])
                    combined_f_e.append(data['f_e'])
                    #os.remove(temp_file)  # 合并后删除临时文件
            if len(combined_sphpos) > 0:
                # 合并所有数据
                combined_sphpos = np.concatenate(combined_sphpos, axis=0)
                combined_smoothlen = np.concatenate(combined_smoothlen, axis=0)
                combined_sphmass_cgs = np.concatenate(combined_sphmass_cgs, axis=0)
                combined_f_e = np.concatenate(combined_f_e, axis=0)

            else:
                print(f"Rank {rank} has no particles to concatenate.")

            # 保存合并后的数据
            combined_temp_file = f"{temp_folder}/block_{block_idx}.npz"
            np.savez(combined_temp_file, sphpos=combined_sphpos, smoothlen=combined_smoothlen, 
                     sphmass_cgs=combined_sphmass_cgs, f_e=combined_f_e)
    reached_ranks = comm.gather(rank, root=0)
    if rank == 0:
        print(f"Ranks that reached save barrier: {reached_ranks}")
    sys.stdout.flush()
    comm.Barrier()  # 确保所有进程在合并完成后继续
    print(f"Memory cleaned after data block saving.")
    sys.stdout.flush()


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
    total_grid_density = np.zeros(grid_shape_tuple, dtype=np.float32)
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


def save_density_data(global_grid_density, grid_size, Lbox, temp_folder):
    # 创建密度网格
    x = np.linspace(0, Lbox, global_grid_density.shape[0])
    y = np.linspace(0, Lbox, global_grid_density.shape[1])
    z = np.linspace(0, Lbox, global_grid_density.shape[2])

    # 使用 meshgrid 创建坐标
    grid_x, grid_y, grid_z = np.meshgrid(x, y, z, indexing='ij')

    # 将坐标组合成三维向量
    coords = np.stack([grid_x, grid_y, grid_z], axis=-1)  # 形状为 (N, N, N, 3)

    # 展平后的密度
    flat_density = global_grid_density.flatten()

    # 将所有内容保存为 .npy 文件
    data = {
        'density': global_grid_density,
        'coords': coords,  # 直接保存三维坐标向量
        'cell_size': grid_size
    }
    np.save(f'{temp_folder}/global_grid_density.npy', data)

    # 保存为 .hdf5 文件
    with h5py.File(f'{temp_folder}/global_grid_density.hdf5', 'w') as hdf:
        hdf.create_dataset('ElectronDensity', data=global_grid_density)
        hdf.create_dataset('Coordinates', data=coords)  # 保存为三维坐标
        hdf.create_dataset('Cell_size', data=grid_size)
    print(f"Final density resutls are stored in {temp_folder}/global_grid_density.hdf5.")
    sys.stdout.flush()
# 红移范围  
z_arr = np.linspace(0, 2, 101)

# 计算共动距离和尺度因子
dC_arr = np.array([comoving_distance(z) for z in z_arr])
a_arr = np.array([scale_factor(z) for z in z_arr])

# 打印表格
if rank == 0:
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
        if rank == 0:
            print("Mass table: {}".format(MassTable))
        NumPart_Total = f["Header"].attrs["NumPart_Total"]
        Boxsize = f["Header"].attrs["BoxSize"]
        if rank == 0:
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
        for j in range(1):
            if nfile == 1:
                fname = "{}.hdf5".format(snapfile[i][0])
            else:
                fname = "{}.{}.hdf5".format(snapfile[i][0], j)
            f = h5py.File(fname, "r")
            #d[i] = f
            NumPart_ThisFile = f["Header"].attrs["NumPart_ThisFile"]
            if rank == 0:
                print("\nreading {}th file.".format(j))
                print("Number of particles in this file: {}".format(NumPart_ThisFile))
                sys.stdout.flush()
            for key in alias_snap.keys():
                if rank == 0:
                    try:
                        print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_snap[key]].attrs["a_scaling"], f[alias_snap[key]].attrs["h_scaling"]))
                        sys.stdout.flush()
                    except: 
                        print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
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
                    if rank == 0:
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
                if rank == 0:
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
reached_ranks = comm.gather(rank, root=0)
if rank == 0:
    print(f"Finish the data-reading part, rank {reached_ranks}")
    sys.stdout.flush()
comm.Barrier()

if __name__ == "__main__":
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
    num_cores = 70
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
        if rank == 0:
            print(f"Start the DM calculate part of {snapfile[ii][0]}")
            sys.stdout.flush()
        sphX_bins = np.linspace(0, Boxsize, Bin_num)
        sphY_bins = np.linspace(0, Boxsize, Bin_num)
        sphZ_bins = np.linspace(0, Boxsize, Bin_num)
        sphpos = data[ii]["sphpos"] * h / a
        Smoothlen = data[ii]['smoothlen'] * h / a
        Smoothlen_max = np.max(Smoothlen)
        print(f"max_smoothlen:{Smoothlen_max}")
        bin_size = Boxsize / Bin_num
        dx = sphX_bins[1] - sphX_bins[0]
        diag = np.sqrt(2)/2*dx
        SPHmass_o = data[ii]["sphmass"]
        SPHmass_cgs = SPHmass_o * SPHmasstocgs
        f_e = data[ii]['n_e']

        # 为每个 Smoothlen 计算
        for i in range(len(Smoothlen)):
            Smoothlen[i] = max(Smoothlen[i], diag)

        if rank == 0:
            print(f"End of assignment")
            sys.stdout.flush()
            memory_monitor()
            print(f"After del data")
            sys.stdout.flush()

        del data
        gc.collect()
        memory_monitor()

        Lbox = int(Boxsize)
        grid_size = 0.2
        block_size = 50
        grid_shape = int(Lbox / grid_size)
        grid_density = np.zeros((grid_shape, grid_shape, grid_shape), dtype=np.float32)

        # 初始化block划分
        num_blocks = int(Lbox // (grid_size * block_size))

        if rank == 0:
            print(f"Rank {rank} starting block boundary expansion and particle classification")
            sys.stdout.flush()

        # **为每个block计算扩展边界**
        extended_block_min_list = []
        extended_block_max_list = []

        for x in range(num_blocks):
            for y in range(num_blocks):
                for z in range(num_blocks):
                    block_min = np.array([x * block_size * grid_size,
                                        y * block_size * grid_size,
                                        z * block_size * grid_size], dtype=np.float32)
                    block_max = block_min + block_size * grid_size

                    extended_block_min = np.mod(block_min - Smoothlen_max, Lbox)
                    extended_block_max = np.mod(block_max + Smoothlen_max, Lbox)

                    extended_block_min_list.append(extended_block_min)
                    extended_block_max_list.append(extended_block_max)

        # 创建粒子到block的映射
        mpi_classify_and_save_particles(sphpos, Smoothlen, SPHmass_cgs, f_e, extended_block_min_list, extended_block_max_list, num_blocks, block_size, grid_size, Lbox, temp_folder, num_cores)
        reached_ranks = comm.gather(rank, root=0)
        if rank == 0:
            print(f"Ranks that reached mpi_classify_save barrier: {reached_ranks}")
        sys.stdout.flush()
        comm.Barrier()

        # MPI 任务分配
        num_blocks_total = num_blocks ** 3
        blocks_per_rank = num_blocks_total // size
        remainder_blocks = num_blocks_total % size
        

        # 分配每个 rank 的 block 范围
        start_block_idx = rank * blocks_per_rank + min(rank, remainder_blocks)
        end_block_idx = start_block_idx + blocks_per_rank + (1 if rank < remainder_blocks else 0)

        #if rank == 0:
        print(f"Rank {rank} handling blocks {start_block_idx} to {end_block_idx - 1}")
        sys.stdout.flush()

        # 初始化全局 density grid 只在 rank 0 上.
        if rank == 0:
            global_grid_density = np.zeros((grid_shape, grid_shape, grid_shape), dtype=np.float32)
        else:
            global_grid_density = None

        # 各个进程处理分配给它的 blocks
        local_grid_density = np.zeros((grid_shape, grid_shape, grid_shape), dtype=np.float32)

        #local_density = process_block(block_idx, total_blocks, temp_folder, num_cores, grid_size, block_size, Lbox)
    # 进一步处理 local_density
        for block_idx in range(start_block_idx, end_block_idx):
            if block_idx == start_block_idx:
                print(f"rank {rank} start process block")
                sys.stdout.flush
            x = (block_idx // (num_blocks ** 2)) % num_blocks
            y = (block_idx // num_blocks) % num_blocks
            z = block_idx % num_blocks

            # 处理当前块
            block_density = process_block(block_idx, num_blocks_total, temp_folder, num_cores, grid_size, block_size, Lbox)

            if block_density is not None:
                # 计算当前块在全局 grid 中的坐标
                x_start, x_end = x * block_size, (x + 1) * block_size
                y_start, y_end = y * block_size, (y + 1) * block_size
                z_start, z_end = z * block_size, (z + 1) * block_size

                # 将结果加入到 local grid
                local_grid_density[x_start:x_end, y_start:y_end, z_start:z_end] = block_density
                # 每隔一定数量的 block_idx 打印进度，避免输出过多信息
            if (block_idx - start_block_idx) % 10 == 0:
                print(f"Rank {rank} processing block_idx {block_idx}")
                sys.stdout.flush()
            if block_idx == end_block_idx-1:
                print(f"rank {rank} finish process block")
                sys.stdout.flush
        print(f"\nrank {rank} max local_grid_density is {np.max(local_grid_density)}")
        sys.stdout.flush()
        #reached_ranks = comm.gather(rank, root=0)
        #if rank == 0:
        print(f"Ranks that reached this barrier: {rank}")
        sys.stdout.flush()
        comm.Barrier()
        # 各个进程将计算结果发送到 rank 0
        if rank == 0:
            global_grid_density = np.zeros_like(local_grid_density)
        comm.Reduce(local_grid_density, global_grid_density, op=MPI.SUM, root=0)
        print(f"rank {rank} reached comm.reduce")
        sys.stdout.flush()
        # 在 rank 0 上输出最终结果
        if rank == 0:
            print(f"Final grid density calculated.")
            save_density_data(global_grid_density, grid_size, Lbox, temp_folder)

        reached_ranks = comm.gather(rank, root=0)
        if rank == 0:
            print(f"Ranks finished: {reached_ranks}")
        sys.stdout.flush()