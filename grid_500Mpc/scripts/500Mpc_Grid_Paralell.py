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
from astropy.cosmology import Planck18 as cosmo
H0 = cosmo.H0
from astropy.constants import G, c, m_e, m_p
from joblib import Parallel, delayed
import multiprocessing
from multiprocessing import Manager, Pool, cpu_count, shared_memory
from multiprocessing import Array, Pool
from tqdm import tqdm
#print(H_mass_frac, He_mass_frac)
f_IGM =  0.65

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

    local_grid_density = np.zeros((int(Lbox // grid_size), int(Lbox // grid_size), int(Lbox // grid_size)), dtype=np.float64)
    cell_volume = (grid_size*MpcTocm)**3  # 计算每个网格单元的体积

    total_weight = 0
    weight_contributions = []

    for i in range(grid_min[0], grid_max[0] + 1):
        for j in range(grid_min[1], grid_max[1] + 1):
            for k in range(grid_min[2], grid_max[2] + 1):
                grid_center = np.array([i, j, k]) * grid_size + grid_size / 2
                grid_center = np.mod(grid_center, Lbox)  # Wrap around the boundary
                distance = np.linalg.norm(np.mod(grid_center - pos + Lbox / 2, Lbox) - Lbox / 2)  # Periodic boundary condition
                weight = M6(distance * 3.086e+24, 0, h * 3.086e+24, 3)  # 使用MpcTocm
                if weight > 0:
                    total_weight += weight
                    weight_contributions.append((i, j, k, weight))

    distributed_mass = 0

    if total_weight == 0:
        nearest_grid = np.round(pos / grid_size).astype(int)
        nearest_grid = np.mod(nearest_grid, Lbox)
        mass_contribution = sphmass * f_e / mp / cell_volume  # 除以体积以获得密度
        local_grid_density[int(nearest_grid[0] % local_grid_density.shape[0]), 
                           int(nearest_grid[1] % local_grid_density.shape[1]), 
                           int(nearest_grid[2] % local_grid_density.shape[2])] += mass_contribution
        distributed_mass += mass_contribution
    else:
        for i, j, k, weight in weight_contributions:
            normalized_weight = weight / total_weight
            mass_contribution = sphmass * f_e * normalized_weight / mp / cell_volume  # 除以体积以获得密度
            local_grid_density[int(i % local_grid_density.shape[0]), 
                               int(j % local_grid_density.shape[1]), 
                               int(k % local_grid_density.shape[2])] += mass_contribution
            distributed_mass += mass_contribution

    return local_grid_density
def process_particle_chunk(start, end, sphpos, smoothlen, sphmass_cgs, f_e, grid_size, Lbox, temp_file):
    local_grid_density = np.zeros((int(Lbox // grid_size), int(Lbox // grid_size), int(Lbox // grid_size)), dtype=np.float64)
    
    for index in tqdm(range(start, end), desc=f'Processing particles {start} to {end}', position=start//chunk_size):
        local_grid_density += weighted_density_contribution(
            sphpos[index], smoothlen[index], sphmass_cgs[index], f_e[index],
            grid_size, Lbox
        )
        
    np.save(temp_file, local_grid_density)
    return temp_file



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





# 假设共动距离为5330 Mpc
dC = 5330

# 求解红移和尺度因子
z, a = find_redshift_and_scale_factor(dC)

# 打印结果
if z is None:
    print("无法求解红移和尺度因子。")
else:
    print("共动距离 dC = {:.2f} Mpc 对应的红移为 z = {:.4f}，尺度因子为 a = {:.4f}".format(dC, z, a))
###############################L50
# sim name, snapshot file, FoF file.
print("Start the data-reading part")
snapfile = [#['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024'],
            #['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024'],
            #['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024'],
            ['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024']
            #['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024']
            #['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024']
            #['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024']
            #['/home/zhaozhang/local/work/L500N1024/snapshot_024/snapshot_024']
            ]

redshifts = [4.440892098500626e-16, 0.1111111125972577, 0.25000000500961095, 0.6666666771559357, 1.0000000144838048]#, 1.200000009978098, 1.3999999990698688,1.6000000024444825,2.0] 
redshifts = [4.440892098500626e-16]
# Print the obtained snapfile and redshifts
for path, redshift in zip(snapfile, redshifts):
    print(redshift, path)
sys.stdout.flush()

# Find the maximum redshift (zmax)
z_max = max(redshifts)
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

#alias_T = {
     #"T": "PartType0/Temperature"
#}  

alias_mass = {
    "sphmass": 0,
    "dmmass": 1,
    "starmass": 4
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
    for key in alias_fof.keys():
        data[i][key] = np.empty((0, 3))
    for key in alias_subfind.keys():
        data[i][key] = np.empty((0, 3))


#data_sub = 
for i in range(len(snapfile)):
    print("\nstart reading data of {}...".format(snapfile[i][0]))
    try:
        fname = "{}.hdf5".format(snapfile[i][0])
        f = h5py.File(fname, "r")
    except:
        fname = "{}.0.hdf5".format(snapfile[i][0])
        f = h5py.File(fname, "r")
    # load header
    a = f["Header"].attrs["Time"]
    z0 = f["Header"].attrs["Redshift"]
    h = f["Header"].attrs["HubbleParam"]
    #Omega_b = f["Parameters"].attrs["OmegaBaryon"]
    Omega_0 = f["Header"].attrs["Omega0"]
    OmegaLambda = f["Header"].attrs["OmegaLambda"]
    comoving = 1
    if comoving == 1:
        print("This is cosmological run. Scaling code values to physical value.")
        print("a = {}, h = {}".format(a, h))
    else:
        print("This is non-cosmological run. Setting a = h = 1.")
        a = h = 1
    MassTable = f["Header"].attrs["MassTable"]
    print("Mass table: {}".format(MassTable))
    NumPart_Total = f["Header"].attrs["NumPart_Total"]
    Boxsize = f["Header"].attrs["BoxSize"]
    print("Total number of particles: {}".format(NumPart_Total))
    nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
    SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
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
            array = np.array(f[alias_snap[key]])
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
   # if i == 0:
    #    try:
     #       fname = "{}.hdf5".format(snapfile[i][1])
     #       f = h5py.File(fname, "r")
     #   except:
     #       fname = "{}.0.hdf5".format(snapfile[i][1])
     #       f = h5py.File(fname, "r")
     #   nfile = f["Header"].attrs["NumFilesPerSnapshot"]
     #   f.close()
     #   for j in range(nfile):
     #       if nfile == 1:
     #           fname = "{}.hdf5".format(snapfile[i][1])
     #       else:
     #           fname = "{}.{}.hdf5".format(snapfile[i][1], j)
     #       f = h5py.File(fname, "r")
     #       for key in alias_fof.keys():
     #           try:
     #               print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_fof[key]].attrs["a_scaling"], f[alias_fof[key]].attrs["h_scaling"]))
     #               sys.stdout.flush()
     #           except: 
     #               print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
     #               sys.stdout.flush()
     #           array = np.array(f[alias_fof[key]])
     #           try:
     #               array *= a**f[alias_fof[key]].attrs["a_scaling"]
     #               array *= h**f[alias_fof[key]].attrs["h_scaling"]
     #           except:
     #               if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
     #                   print(a_scaling[key], a_scaling[key], key)
     #                   array = array
     #               else:
    #                  array *= a**int(a_scaling[key])
    #                    array *= h**int(h_scaling[key])
    #            if len(np.shape(array)) == 1:
     #              # scalar value
      #              data[i][key] = np.append(data[i][key], array)
       #         else:
       #             # vector value
       #             data[i][key] = np.vstack((data[i][key], array))
        #        del array
        #    for key in alias_subfind.keys():
        #        try:
        #            print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_subfind[key]].attrs["a_scaling"], f[alias_subfind[key]].attrs["h_scaling"]))
        #            sys.stdout.flush()
        #        except: 
        #            print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
        #            sys.stdout.flush()
        #        array = np.array(f[alias_subfind[key]])
         #       try:
         #           array *= a**f[alias_fof[key]].attrs["a_scaling"]
         #           array *= h**f[alias_fof[key]].attrs["h_scaling"]
         #       except:
         #           if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
         #               array = array
         #           else:
          #              array *= a**int(a_scaling[key])
          #              array *= h**int(h_scaling[key])
          #      if len(np.shape(array)) == 1:
          #          # scalar value
          #          data[i][key] = np.append(data[i][key], array)
          #      else:
                    # vector value
         #           data[i][key] = np.vstack((data[i][key], array))
         #       del array
         #   f.close()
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
#    r2 \
#        = (data[i]["dmpos"].T[0] - data[i]["halopos"][0][0])**2 \
#        + (data[i]["dmpos"].T[1] - data[i]["halopos"][0][1])**2\
#        + (data[i]["dmpos"].T[2] - data[i]["halopos"][0][2])**2
#    data[i]["dmlogr"] = np.log10(np.sqrt(r2))
#    data[i]["starlogr"] = np.log10(np.sqrt(r2))
#    data[i]["starX"] = data[i]["starpos"].T[0] 
#    data[i]["starY"] = data[i]["starpos"].T[1] 
 #   data[i]["starZ"] = data[i]["starpos"].T[2] 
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
mp = m_p.to(u.g).value
for ii in range(Snap_num):
    ne_LC_shifted = np.zeros([LC_num, n_bins])
    ne_LC_Ion_shifted = np.zeros([LC_num, n_bins])
    DM_IGM_LC = np.zeros([LC_num, DM_IGM_num]) 
    Lbox =  Boxsize
    #L = Lbox-1.0/10*Boxsize
    L = Lbox
    print("Start the DM calucalte part of{}".format(snapfile[ii][0]))
    sys.stdout.flush()
    sphX_bins = np.linspace(0, Boxsize, Bin_num)
    sphY_bins = np.linspace(0, Boxsize, Bin_num)
    sphZ_bins = np.linspace(0, Boxsize, Bin_num)
    sphpos = data[ii]["sphpos"]*h/a
    # 进行 query_ball_point 调用
    Smoothlen = data[ii]['smoothlen']*h/a
    bin_size = Boxsize / Bin_num
    dx = sphX_bins[1] - sphX_bins[0]
    dy = sphY_bins[1] - sphY_bins[0]
    dz = sphZ_bins[1] - sphZ_bins[0]
    diag = np.sqrt(2)/2*dx
    for i in range(len(Smoothlen)):
        Smoothlen[i] = max(Smoothlen[i], diag)   
    #sphX = data[ii]["sphX"]*h/a
    #sphY = data[ii]["sphX"]*h/a
    #sphZ = data[ii]["sphZ"]*h/a
    #F_e = data[ii]["n_e"]
    #F_HI = data[ii]["n_HI"]
    #F_HII = data[ii]["n_HII"]
    #F_HeI = data[ii]["n_HeI"]
    #F_HeII = data[ii]["n_HeII"]
    #F_HeIII = data[ii]["n_HeIII"]
    dS = bin_size**2
    dV = (bin_size*MpcTocm)**3
    SPHmass_o = data[ii]["sphmass"] #################The SPHmass not considering the Smoothing length###########
    SPHmass_cgs = SPHmass_o*SPHmasstocgs
    #SPHrho = data[ii]["rho"]*SPHdensitytocgs###density
    f_e = data[ii]['n_e']
    z_low = redshifts[ii]
    #z_up = redshifts[ii+1]
    #f_nHI = data[ii]['n_HI']
    #f_nHII = data[ii]['n_HII']
    #f_nHeI = data[ii]['n_HeI']
    #f_nHeII = data[ii]['n_HeII']
    #f_nHeIII = data[ii]['n_HeIII']
    Lbox = int(Boxsize)

    grid_size = 5  # 可以根据需要调整网格大小
    grid_shape = int(Lbox // grid_size)
      # Total number of elements in the grid
# 创建共享管理器
    particle_num = len(sphpos)

    Lbox = int(Lbox)
    grid_size = int(grid_size)
    grid_shape = int(Lbox // grid_size)
    grid_shape_tuple = (grid_shape, grid_shape, grid_shape)
    grid_density = np.zeros(grid_shape_tuple, dtype=np.float64)
    
    num_cores = multiprocessing.cpu_count()
    #chunk_size = particle_num // num_cores
    chunk_size = particle_num // (num_cores * 10)  # Further divide the chunks
    temp_files = [f'temp_grid_density_{core}.npy' for core in range(num_cores * 10)]
    pool = Pool(processes=num_cores*5)
    results = []
    for core in range(num_cores * 10):  # Increase the number of chunks
        start = core * chunk_size
        end = (core + 1) * chunk_size if core != num_cores * 10 - 1 else particle_num
        temp_file = temp_files[core]
        results.append(pool.apply_async(process_particle_chunk, (start, end, sphpos, Smoothlen, SPHmass_cgs, f_e, grid_size, Lbox, temp_file)))
    pool.close()
    pool.join()

    total_grid_density = np.zeros(grid_shape_tuple, dtype=np.float64)

    print(f"Start Sum-up:")
    for temp_file in temp_files:
        total_grid_density += np.load(temp_file)

    print(f"max_grid_density: {np.max(total_grid_density)}")

    output_file = 'grid_density_parallel.h5'
    with h5py.File(output_file, 'w') as f:
        f.create_dataset('grid_density', data=total_grid_density)
        f.attrs['grid_shape'] = grid_shape_tuple
        f.attrs['grid_size'] = grid_size
        f.attrs['Lbox'] = Lbox

    print(f"Grid density data saved to {output_file}")