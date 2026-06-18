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
from mpi4py import MPI
import subprocess

print("import succeed")
sys.stdout.flush()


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


def get_mpi_datatype(np_dtype):
    if np_dtype == np.float64:
        return MPI.DOUBLE
    elif np_dtype == np.float32:
        return MPI.FLOAT
    elif np_dtype == np.int32:
        return MPI.INT
    elif np_dtype == np.int64:
        return MPI.LONG
    # ... you can continue adding conditions for other data types ...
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
    except:
        return None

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

def calc_ne_LC_shifted(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e,f_nHII, f_nHeII,f_nHeIII, mp, Smoothlen):
    ne_LC_shifted_k_i = 0
    ne_LC_Ion_shifted_k_i = 0
    idx_LC, dist_LC = find_particles_within_RV(sphpos, LC_shifted[k][i], h_smooth_max, Lbox)
    for j in range(len(idx_LC)):
        if idx_LC[j] >= len(sphpos):
            idx_LC[j] = idx_LC[j] - len(sphpos)
        if idx_LC[j] < len(sphpos):
            idx_LC[j] = idx_LC[j]
        if dist_LC[j] >= Smoothlen[idx_LC[j]]:
             continue
        else:
            weight = M6(dist_LC[j]*MpcTocm, 0, Smoothlen[idx_LC[j]]*MpcTocm, 3)
            ne_LC_shifted_k_i += SPHmass_cgs[idx_LC[j]]*f_e[idx_LC[j]]/mp * weight
            ne_LC_Ion_shifted_k_i += SPHmass_cgs[idx_LC[j]]*f_nHII[idx_LC[j]] * weight/mp + SPHmass_cgs[idx_LC[j]]*f_nHeII[idx_LC[j]]/mp * weight + SPHmass_cgs[idx_LC[j]]/2*f_nHeIII[idx_LC[j]]/mp * weight
    if (k*n_bins + i)%400 == 0:
        print("This is the %d steps" %(k*n_bins + i))
        end_time = time.time()  # 记录程序结束时间
        run_time = end_time - start_time  # 计算程序运行时间，单位为秒
        print(f"程序已运行时间为：{run_time:.2f}秒 " + "\nfor {}".format(snapfile[ii][0]))
        print(f"程序剩余时间约为：{((Snap_num*LC_num*n_bins/(k*n_bins + i +1e-30)*run_time-run_time)/3600):.2f}小时"+"\nfor {}".format(snapfile[ii][0]))
        sys.stdout.flush()
    return ne_LC_shifted_k_i, ne_LC_Ion_shifted_k_i

def calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen):
    ne_LC_shifted_k_i = 0
    idx_LC, dist_LC = find_particles_within_RV(sphpos, LC_shifted[k][i], h_smooth_max, Lbox)
    for j in range(len(idx_LC)):
        if idx_LC[j] >= len(sphpos):
            idx_LC[j] = idx_LC[j] - len(sphpos)
        if idx_LC[j] < len(sphpos):
            idx_LC[j] = idx_LC[j]
        if dist_LC[j] >= Smoothlen[idx_LC[j]]:
             continue
        else:
            weight = M6(dist_LC[j]*MpcTocm, 0, Smoothlen[idx_LC[j]]*MpcTocm, 3)
            ne_LC_shifted_k_i += SPHmass_cgs[idx_LC[j]]*f_e[idx_LC[j]]/mp * weight
    if (k*n_bins + i)%400 == 0:
        print("This is the %d steps" %(k*n_bins + i))
        end_time = time.time()  # 记录程序结束时间
        run_time = end_time - start_time  # 计算程序运行时间，单位为秒
        print(f"程序已运行时间为：{run_time:.2f}秒 " + "\nfor {}".format(snapfile[ii][0]))
        print(f"程序剩余时间约为：{((Snap_num*LC_num*n_bins/(k*n_bins + i +1e-30)*run_time-run_time)/3600):.2f}小时"+"\nfor {}".format(snapfile[ii][0]))
        sys.stdout.flush()
    return ne_LC_shifted_k_i




comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
# 假设共动距离为5330 Mpc
dC = 5330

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
Data_path = "/sqfs/work/hp230089/z6b340/Data/L500N1024/"
file_N_min = 19
snapfile = []
snapshot_dirs = [name for name in os.listdir(Data_path) if re.match(r'snapshot_\d+', name)]
numbers = [int(re.findall(r'\d+', name)[0]) for name in snapshot_dirs]
numbers.sort(reverse=True)

redshifts = []
prev_redshift = None  # To keep track of the previous redshift

for num in numbers:
    if num >= file_N_min:
        snap_dir = "snapshot_{:03d}".format(num)
        full_path = os.path.join(Data_path, snap_dir, snap_dir)
        with h5py.File(full_path + ".0.hdf5", "r") as f:
            redshift = f["Header"].attrs["Redshift"]
            if prev_redshift is None or redshift - prev_redshift >= 0.15:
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
     #"T": "PartType0/Temperature"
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
    for key in alias_T.keys():
        data[i][key] = np.empty((0, 3))
    #for key in alias_fof.keys():
        #data[i][key] = np.empty((0, 3))
    #for key in alias_subfind.keys():
        #data[i][key] = np.empty((0, 3))


#data_sub = 
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
snapfile_len = len(snapfile)

# Ensure that the minimum number of files each rank handles is at least 1.
# Distribute the remainder among the first few ranks.
effective_size = size - 1
base_per_rank = snapfile_len // effective_size
remainder = snapfile_len % effective_size
if rank == size - 1:  # 假设存储进程是最后一个rank
    start_idx = end_idx = 0  # 不给存储进程分配任务
else:
    # 其他进程如往常一样分配任务
    start_idx = rank * base_per_rank + min(rank, remainder)
    end_idx = start_idx + base_per_rank + (1 if rank < remainder else 0)
if start_idx < snapfile_len:
    print("Rank:", rank, "Start index:", start_idx, "End index:", end_idx)
    sys.stdout.flush()
for i in range(start_idx, end_idx):
    try:
        # 数据读取代码
    #for i in range(len(snapfile)):     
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
        h = f["Header"].attrs["HubbleParam"]
        #Omega_b = f["Parameters"].attrs["OmegaBaryon"]
        Omega_0 = f["Header"].attrs["Omega0"]
        OmegaLambda = f["Header"].attrs["OmegaLambda"]
        comoving = 1
        a = comm.bcast(a, root=0)
        z0 = comm.bcast(z0, root=0)
        h = comm.bcast(h, root=0)
        Omega_0 = comm.bcast(Omega_0, root=0)
        OmegaLambda = comm.bcast(OmegaLambda, root=0)

        if comoving == 1:
            print("This is cosmological run. Scaling code values to physical value.")
            print("a = {}, h = {}".format(a, h))
            sys.stdout.flush()
        else:
            print("This is non-cosmological run. Setting a = h = 1.")
            sys.stdout.flush()
            a = h = 1
        MassTable = f["Header"].attrs["MassTable"]
        print("Mass table: {}".format(MassTable))
        NumPart_Total = f["Header"].attrs["NumPart_Total"]
        Boxsize = f["Header"].attrs["BoxSize"]
        print("Total number of particles: {}".format(NumPart_Total))
        sys.stdout.flush()
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
        SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
        SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
        Boxsize = comm.bcast(Boxsize, root=0)
        nfile = comm.bcast(nfile, root=0)
        SPHdensitytocgs = comm.bcast(SPHdensitytocgs, root=0)
        SPHmasstocgs = comm.bcast(SPHmasstocgs, root=0)
        f.close()
        sys.stdout.flush()
        # load particle data
        for j in range(20):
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
            for key in alias_T.keys():
                print("loading {}.\n\tmultipling by a^0 h^-0 to get physical value".format(key))
                    # load particle mass from particle data
                sys.stdout.flush()
                array = np.array(f["{}".format(alias_T[key])])
                data[i][key] = np.append(data[i][key], array)
                del array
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
storage_rank = size - 1


# Initialize data size array
all_sizes = {key: np.zeros(len(data), dtype=int) for key in data[0].keys()}
print(f"Rank {rank}: Initialized data sizes.")
# If the current process is not a stored process, perform the calculation task
empty_buffer = np.array([], dtype=np.float32)
j = rank 
#for j in range(len(data)):
if rank != storage_rank:
    print("Here is work_rank")
    print(f"Rank: {rank}, Total Ranks: {size}")
    sys.stdout.flush()
    #for j in range(len(data)):
    print(f"Rank {rank}: Processing data iteration {j}.")
    sys.stdout.flush()
    local_sizes = {key: np.zeros(len(data), dtype=int) for key in data[0].keys()}
    for i in range(start_idx, end_idx):
        for key in data[i].keys():
            local_sizes[key][i] = len(data[i][key])

    for key in local_sizes:
        #print(f"Rank {rank}, Key {key} - Local Sizes: {local_sizes[key]}")
        #print(f"Rank {rank}, Key {key} - All Sizes before Allreduce: {all_sizes[key]}")
        sys.stdout.flush()  
        comm.Allreduce(local_sizes[key], all_sizes[key], op=MPI.SUM)
        print(f"Rank {rank}, Key {key} - All Sizes after Allreduce: {all_sizes[key]}")
        sys.stdout.flush()
    for key in data[j].keys():
        print(f"Rank {rank}: Gathering data for key {key}.")
        sys.stdout.flush()
        for i in range(start_idx, end_idx):
            send_data = np.array(data[i][key], dtype=np.float32)
            is_3d_coord = send_data.ndim == 2 and send_data.shape[1] == 3
            if is_3d_coord:
                send_data = send_data.ravel()
            mpi_dtype = get_mpi_datatype(send_data.dtype)
            comm.Gatherv(sendbuf=send_data, recvbuf=None, root=storage_rank)
            # Print the size of send_data
            print(f"Rank {rank}: Size of send_data for key {key} in iteration {i} is {send_data.size}.")
            sys.stdout.flush()
        print(f"Rank {rank}: Finished gathering for key {key}.")
        sys.stdout.flush()
    total, used, free = get_free_memory()
    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
    sys.stdout.flush()
    #comm.Barrier()
    print(f"Rank {rank}: Iteration {j} done.")

else:  # If the current process is a stored process
    print("Here is storage_rank")
    print(f"Rank {rank}: Started as a storage_rank.")
    sys.stdout.flush()
    #for j in range(len(data)):
    print(f"Rank {rank}: Storage iteration {j}.")
    sys.stdout.flush()
    local_sizes = {key: np.zeros(len(data), dtype=int) for key in data[0].keys()}
    for i in range(start_idx, end_idx):
        for key in data[i].keys():
            local_sizes[key][i] = len(data[i][key])

    for key in local_sizes:
        print(f"Rank {rank}, Key {key} - Local Sizes: {local_sizes[key]}")
        print(f"Rank {rank}, Key {key} - All Sizes before Allreduce: {all_sizes[key]}")
        sys.stdout.flush() 
        comm.Allreduce(local_sizes[key], all_sizes[key], op=MPI.SUM)
        print(f"Rank {rank}, Key {key} - All Sizes after Allreduce: {all_sizes[key]}")
        sys.stdout.flush()
    recv_buffers = {}
    displacements = {}

    for key in data[0].keys():
        print(f"Rank {rank}: Receiving data for key {key}.")
        sys.stdout.flush()
        # Include the storage_rank's size which is 0
        extended_all_sizes = np.concatenate([all_sizes[key], [0]])
        # 判断是否为3D坐标
        is_3d_coord = (data[0][key].ndim == 2 and data[0][key].shape[1] == 3)
        # 根据数据类型确定因子
        three_dim_keys = ['sphpos']
        is_3d_coord = key in three_dim_keys
        factor = 3 if is_3d_coord else 1
        # 调整接收缓冲区的大小
        recv_buffers[key] = np.empty(factor * sum(extended_all_sizes), dtype=np.float64)

        # 调整各进程发送数据的大小
        extended_all_sizes = [factor * size for size in extended_all_sizes]
        #recv_buffers[key] = np.empty(sum(all_sizes[key]), dtype=np.float32)
        displacements[key] = np.cumsum(extended_all_sizes) - extended_all_sizes
        mpi_dtype = get_mpi_datatype(np.float64)
        print(f"Before Gatherv at rank {rank}, key: {key}, recv_buffers size: {len(recv_buffers[key])}, all_sizes: {all_sizes[key]}, extended_all_sizes: {extended_all_sizes}, displacements: {displacements[key]}")
        sys.stdout.flush()

        # Check the extended_all_sizes array
        size = comm.Get_size()
        expected_recv_buffer_size = sum(extended_all_sizes)
        if len(extended_all_sizes) != size:  # size is the total number of MPI ranks
            print(f"Error at Rank {rank}: extended_all_sizes has incorrect length. Expected: {size}, Got: {len(extended_all_sizes)}")
            sys.stdout.flush()
        # Check displacements for negative or out-of-range values
        print(f"expected_recv_buffer_size: {expected_recv_buffer_size}")
        sys.stdout.flush()
        invalid_displacements = []
        for displacement in displacements[key]:
            if displacement < 0 or displacement >= expected_recv_buffer_size:
                invalid_displacements.append(displacement)
                print(f"Rank {rank}: Invalid displacement value for key {key}. expected_recv_buffer_size: {displacement}")
                sys.stdout.flush()
        
        actual_recv_buffer_size = len(recv_buffers[key])
        if expected_recv_buffer_size != actual_recv_buffer_size:
            print(f"Rank {rank} - Error for key {key}: Expected recv_buffer size: {expected_recv_buffer_size}, Actual: {actual_recv_buffer_size}")    
            sys.stdout.flush()
        print(f"Rank {rank} - Key {key} extended_all_sizes length: {len(extended_all_sizes)}, recv_buffers[key] length: {actual_recv_buffer_size}")
        sys.stdout.flush()
        print(f"Debugging Gatherv at Rank {rank}:") 
        print(f"sendbuf empty_buffer type: {type(empty_buffer)}, shape: {empty_buffer.shape}, dtype: {empty_buffer.dtype}")
        print(f"recv_buffers[key] type: {type(recv_buffers[key])}, shape: {recv_buffers[key].shape}, dtype: {recv_buffers[key].dtype}")
        print(f"extended_all_sizes type: {type(extended_all_sizes)}, content: {extended_all_sizes}")
        print(f"displacements[key] type: {type(displacements[key])}, content: {displacements[key]}")
        print(f"mpi_dtype: {mpi_dtype}")
        sys.stdout.flush()
        mpi_dtype = get_mpi_datatype(recv_buffers[key].dtype)
        extended_all_sizes = np.array(extended_all_sizes, dtype=np.int64)
        displacements[key] = np.array(displacements[key], dtype=np.int64)
        comm.Gatherv(sendbuf=empty_buffer, recvbuf=[recv_buffers[key],extended_all_sizes, displacements[key], mpi_dtype], root=storage_rank)
        print(f"After Gatherv at rank {rank}, key: {key}")
        sys.stdout.flush()
        #comm.Barrier()
        print(f"Rank {rank}: Data received for key {key}.")
        sys.stdout.flush()
        # 数据处理、重塑、合并等操作…
        if isinstance(recv_buffers[key], np.ndarray) and len(recv_buffers[key]) % 3 == 0:
            original_data = recv_buffers[key].copy()
            recv_buffers[key] = original_data.reshape(-1, 3)

        merged_data = []
        offset = 0
        for size in all_sizes[key]:
            merged_data.extend(recv_buffers[key][offset:offset+size])
            offset += size
        offset = 0
        for j, size in enumerate(all_sizes[key]):
            data[j][key] = merged_data[offset:offset+size]
            offset += size

        print(f"Rank {rank}, Key: {key}, Merged data length: {len(merged_data)}")
        sys.stdout.flush()
        #print("data:", data[0][key], data[1][key],data[2][key],data[3][key])
        sys.stdout.flush()
        #print(f"Rank {rank}: data {j}{key} length : {len(data[j][key])}")
        #sys.stdout.flush()
        total, used, free = get_free_memory()
        print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
        sys.stdout.flush()
        del merged_data
        del recv_buffers[key]
    print(f"Rank {rank}: Storage iteration {j} done.")
#del all_sizes  # 在外部循环的每次迭代结束后删除
#del recv_buffers
    del local_sizes  # 在外部循环的每次迭代结束后删除
#all_sizes = {key: np.zeros(len(data), dtype=int) for key in data[0].keys()}
    comm.Barrier()

    
print(f"Rank {rank}: Finished storage processing.")
sys.stdout.flush()
print("len_data:", len(data))
sys.stdout.flush()
print("data:", data[0][key][0:2], data[1][key][0:2],data[2][key][0:2],data[3][key][0:2])
sys.stdout.flush()
print("Memory usage with sys.getsizeof:", sys.getsizeof(data))
sys.stdout.flush()
comm.Barrier()
# computing radial profiles
# log radius
for i in range(len(snapfile)):
#    r2 \
#        = (data[i]["sphpos"].T[0] - data[i]["halopos"][0][0])**2 \
#       + (data[i]["sphpos"].T[1] - data[i]["halopos"][0][1])**2\
#       + (data[i]["sphpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["sphX"] = data[i]["sphpos"].T[0] 
    data[i]["sphY"] = data[i]["sphpos"].T[1] 
    data[i]["sphZ"] = data[i]["sphpos"].T[2] 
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
X_num = 10
Y_num = 10
LC_num = 100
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
Bin_num = 200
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
    sphpos = data[ii]["sphpos"]*h
    # 进行 query_ball_point 调用
    Smoothlen = data[ii]['smoothlen']
    bin_size = Boxsize / Bin_num
    dx = sphX_bins[1] - sphX_bins[0]
    dy = sphY_bins[1] - sphY_bins[0]
    dz = sphZ_bins[1] - sphZ_bins[0]
    diag = np.sqrt(2)/2*dx
    for i in range(len(Smoothlen)):
        Smoothlen[i] = max(Smoothlen[i], diag)   
    print("Smoothlen = " , len(Smoothlen))
    sys.stdout.flush
    sphX = data[ii]["sphX"]*h
    sphY = data[ii]["sphX"]*h
    sphZ = data[ii]["sphZ"]*h
    F_e = data[ii]["n_e"]
    #F_HI = data[ii]["n_HI"]
    #F_HII = data[ii]["n_HII"]
    #F_HeI = data[ii]["n_HeI"]
    #F_HeII = data[ii]["n_HeII"]
    #F_HeIII = data[ii]["n_HeIII"]
    dS = bin_size**2
    dV = (bin_size*MpcTocm)**3
    SPHmass_o = data[ii]["sphmass"] #################The SPHmass not considering the Smoothing length###########
    SPHmass_cgs = SPHmass_o*SPHmasstocgs
    SPHrho = data[ii]["rho"]*SPHdensitytocgs###density
    f_e = data[ii]['n_e']
    #f_nHI = data[ii]['n_HI']
    #f_nHII = data[ii]['n_HII']
    #f_nHeI = data[ii]['n_HeI']
    #f_nHeII = data[ii]['n_HeII']
    #f_nHeIII = data[ii]['n_HeIII']
    z_low = redshifts[ii]
    z_up = redshifts[ii+1]
    # 达到高红移处，对两个BOX进行重叠处理
    while (z_temp < z_up):   
        print("z_temp<z_up")
        print("z_temp",z_temp)
        print("z_up",z_up)
        sys.stdout.flush()
        if rank == 0:       
            d_index = np.zeros(3)
            d_index[0] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
            d_index[1] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
            d_index[2] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
            random_num_0_2 = random.randint(0, 2)
            d_index[random_num_0_2] = 1*np.sign(d_index[random_num_0_2])
            m = 1/d_index[0]
            n = 1/d_index[1]
            o = 1/d_index[2]
            m = comm.bcast(m, root=0)
            n = comm.bcast(n, root=0)
            o = comm.bcast(o, root=0)
            random_num_0_2 = comm.bcast(random_num_0_2, root=0)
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
        tan_alpha = np.sum(sphpos * u1, axis=1) / np.sum(sphpos * u3, axis=1)
        tan_delta = np.sum(sphpos * u2, axis=1) / np.sum(sphpos * u3, axis=1)
        # Select light cone within field limits
        #in_field = np.abs(tan_alpha) <= alpha_max
        #in_field &= np.abs(tan_delta) <= delta_max


        Bin_edges = np.linspace(0, LC_length, n_bins+1)
        Bin_edges_shifted = np.linspace(LC_length_total, LC_length_total+LC_length, n_bins+1)
        Bin_centers = (Bin_edges[:-1] + Bin_edges[1:]) / 2
        Bin_centers_shifted = (Bin_edges_shifted[:-1] + Bin_edges_shifted[1:]) / 2
        print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
        sys.stdout.flush()
        print("  Bin_centers  =",   Bin_centers_shifted)
        sys.stdout.flush()
        print("  LC_length  =",   LC_length )
        sys.stdout.flush()
        Bin_centers_shifted_tot.append(Bin_centers_shifted)
        Bin_centers_pos = np.array([u3*x for x in Bin_centers])
        h_smooth_max = np.max(Smoothlen)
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
        print("  LC_length  =",   LC_length )
        sys.stdout.flush()
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()  # 获取当前进程的编号
        size = comm.Get_size()  # 获取总进程数

        # 根据光锥数量分配任务
        tasks_per_process = LC_num // size

        start_task = rank * tasks_per_process
        if rank == size - 1:  # 最后一个进程
            end_task = LC_num
        else:
            end_task = start_task + tasks_per_process

        all_results = []

        # 为每个进程分配任务
        for task in range(start_task, end_task):
            k = task
            results_for_current_LC = []
            for i in range(n_bins):
                result = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen)
                results_for_current_LC.append(result)
            all_results.append(results_for_current_LC)

        # 汇总所有结果
        gathered_results = comm.gather(all_results, root=0)
        comm.Barrier()
        if rank == 0:  # 主进程
            ne_LC_shifted = np.zeros((LC_num, n_bins))
            for k in range(LC_num):
                for i in range(n_bins):
                    ne_LC_shifted[k][i] = gathered_results[k][i]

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

        X_Bound_shift += L/(m*(random_num_0_2 != 0) + np.sign(m)*(random_num_0_2 == 0))
        Y_Bound_shift += L/(n*(random_num_0_2 != 1) + np.sign(n)*(random_num_0_2 == 1))
        Z_Bound_shift += L/(o*(random_num_0_2 != 2) + np.sign(o)*(random_num_0_2 == 2))
        print("Before update: LC_length_total =", LC_length_total)
        sys.stdout.flush()
        print("LC_length =", LC_length)
        sys.stdout.flush()
        LC_length_total +=  LC_length
        print("After update: LC_length_total =", LC_length_total)
        print("LC_length =", LC_length)
        sys.stdout.flush()
        print("z_low: ", z_low, "z_up: ", z_up, "z_temp: ", z_temp)
        sys.stdout.flush()
        D_C_up = comoving_distance(z_up)
        D_C = comoving_distance(z_temp)
        print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total,  "LC_length: ", LC_length)
        sys.stdout.flush()
        z_temp,_ = find_redshift_and_scale_factor(LC_length_total)
        D_C = comoving_distance(z_temp)
        z_temp_tot.append(z_temp)
        print("Bound = ", X_Bound_shift,Y_Bound_shift,Z_Bound_shift )
        #print("m,n,o = ", m,n,o)
        #print("u3 = ", u3)
        #print("random_0_2", random_num_0_2)
        print("z_low: ", z_low, "z_up: ", z_up, "z_temp_update: ", z_temp)
        sys.stdout.flush()
        print("D_C_up: ", D_C_up, "DC_update: ", D_C , "LC_length_total_update: ", LC_length_total )
        sys.stdout.flush()
        #print("ne_LC_shifted", ne_LC_shifted)
        #print("ne = ", ne_LC_shifted)
        #print("LC_shifted = ", LC_shifted)
       # print(" ne_LC_shifted_tot =",  ne_LC_shifted_tot)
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
        print("z_temp>=z_up")
        print("z_temp",z_temp)
        print("z_up",z_up)
        sys.stdout.flush()
        # 计算重叠区域的范围（立方体边长）
        overlap_range = 10.0  # 重叠区域为一个立方体，边长为10Mpc
        # 计算重叠区域的起始和结束坐标
            # 计算重叠区域的起始和结束坐标
        SPHmass_o_low = SPHmass_o
        SPHrho_low = SPHrho
        sphpos_up = data[ii+1]['sphpos']*h
        sphX_up = data[ii+1]["sphX"]*h
        sphY_up = data[ii+1]["sphX"]*h
        sphZ_up = data[ii+1]["sphZ"]*h
        F_e_up = data[ii+1]["n_e"]
        #F_HI_up = data[ii+1]["n_HI"]
        #F_HII_up = data[ii+1]["n_HII"]
        #F_HeI_up = data[ii+1]["n_HeI"]
        #F_HeII_up = data[ii+1]["n_HeII"]
        #F_HeIII_up = data[ii+1]["n_HeIII"]
        SPHmass_o_up = data[ii+1]["sphmass"] #################The SPHmass not considering the Smoothing length###########
        SPHmass_cgs_up = SPHmass_o_up*SPHmasstocgs
        SPHrho_up = data[ii+1]["rho"]*SPHdensitytocgs###density
        f_e_up = data[ii+1]['n_e']
        #f_nHI_up = data[ii+1]['n_HI']
        #f_nHII_up = data[ii+1]['n_HII']
        #f_nHeI_up = data[ii+1]['n_HeI']
        #f_nHeII_up = data[ii+1]['n_HeII']
        #f_nHeIII_up = data[ii+1]['n_HeIII']
        Smoothlen_up = data[ii+1]['smoothlen']
        #print("Smoothlen",len(Smoothlen))
        #print("Smoothlen_up",len(Smoothlen_up))
        #sys.stdout.flush()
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
                if np.sign(d_index[random_num_0_2])  > 0:
                    imin, imax = LC_origin[i*Y_num+j, random_num_0_2 ]%Lbox, (LC_origin[i*Y_num+j, random_num_0_2 ] + overlap_range*np.sign(d_index[random_num_0_2]))%Lbox
                if np.sign(d_index[random_num_0_2])  < 0:
                    imax, imin = LC_origin[i*Y_num+j, random_num_0_2 ]%Lbox, (LC_origin[i*Y_num+j,random_num_0_2 ] + overlap_range*np.sign(d_index[random_num_0_2]))%Lbox
                # 找到所有满足条件的粒子的索引
                print("imax, imin = ", imax, imin)
                sys.stdout.flush()
                if imax >= imin:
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
                    print("sphpos_up.shape:", sphpos_up.shape)
                    sys.stdout.flush()
                    print("selected index: ", (sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax))
                    sys.stdout.flush()
                    print("index length: ", len((sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)))
                    sys.stdout.flush()
                    print("index_selected length: ", len(sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)]))
                    sys.stdout.flush()
                    print("kdtree_search",  kdtree_low.query_ball_point(sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)], r=0))
                    sys.stdout.flush()
                    selected_indices = (sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)
                    fixed_query_point = [1, 1, 1]  # 用固定的坐标代替 sphpos 中的条件
                    #indices_low = kdtree_low.query_ball_point(fixed_query_point, r=0)
                    indices_low = safe_query_ball_point(kdtree_low, sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)])
                    indices_up = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= imin) & (sphpos_up[:, random_num_0_2] <= imax)])
                    indices_low = [item for sublist in indices_low for item in sublist]
                    indices_up = [item for sublist in indices_up for item in sublist]
                    rest_indices_up1 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] <= imin)])
                    rest_indices_up2 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= imax)])
                    rest_indices_up1 = [item for sublist in rest_indices_up1 for item in sublist]
                    rest_indices_up2 = [item for sublist in rest_indices_up2 for item in sublist]
                    weight_up = (imax - sphX_up[indices_up]) / overlap_range
                    weight_low= 1.0 - (imax - sphX[indices_low]) / overlap_range
                    sphpos_up_nonover1 = sphpos_up[rest_indices_up1]       
                    sphpos_low_overlap = sphpos[indices_low] ##choose the position of the two BOXes 
                    sphpos_up_overlap = sphpos_up[indices_up]
                    sphpos_up_nonover2 = sphpos_up[rest_indices_up2]
                    SPHmass_cgs_up_nonover1 = SPHmass_o_up[rest_indices_up1]*SPHmasstocgs  ##Non-overlapping particles in lower box 
                    SPHmass_cgs_low_overlap  = SPHmass_o[indices_low]*weight_low*SPHmasstocgs   ##Overlapping particles in lower box 
                    SPHmass_cgs_up_overlap = SPHmass_o_up[indices_up]*weight_up*SPHmasstocgs ##Overlapping particles in higher box
                    SPHmass_cgs_up_nonover2 = SPHmass_o_up[rest_indices_up2]*SPHmasstocgs  ##Non-overlapping particles in higher box
                    SPHrho_up_nonover1 = SPHrho_up[rest_indices_up1]###density
                    SPHrho_low_overlap = SPHrho_low[indices_low]*weight_low
                    SPHrho_up_overlap = SPHrho_up[indices_up]*weight_up###density
                    SPHrho_up_nonover2 = SPHrho_up[rest_indices_up1]
                    f_e_up_nonover1 = f_e_up[rest_indices_up1] 
                    f_e_low_overlap  = f_e[indices_low] 
                    f_e_up_overlap  = f_e_up[indices_up]
                    f_e_up_nonover2  = f_e_up[rest_indices_up2]  
                    #f_nHII_up_nonover1 = f_nHII_up[rest_indices_up1] 
                    #f_nHII_low_overlap  = f_nHII[indices_low] 
                    #f_nHII_up_overlap  = f_nHII_up[indices_up]
                    #f_nHII_up_nonover2  = f_nHII_up[rest_indices_up2]
                    #f_nHeII_up_nonover1 = f_nHeII_up[rest_indices_up1] 
                    #f_nHeII_low_overlap  = f_nHeII[indices_low] 
                    #f_nHeII_up_overlap  = f_nHeII_up[indices_up]
                    #f_nHeII_up_nonover2  = f_nHeII_up[rest_indices_up2]  
                    #f_nHeIII_up_nonover1 = f_nHeIII_up[rest_indices_up1] 
                    #f_nHeIII_low_overlap  = f_nHeIII[indices_low] 
                    #f_nHeIII_up_overlap  = f_nHeIII_up[indices_up]
                    #f_nHeIII_up_nonover2  = f_nHeIII_up[rest_indices_up2]  
                    Smoothlen_up_nonover1 = Smoothlen_up[rest_indices_up1] 
                    Smoothlen_low_overlap = Smoothlen[indices_low]
                    Smoothlen_up_overlap = Smoothlen_up[indices_up]
                    Smoothlen_up_nonover2 = Smoothlen_up[rest_indices_up2]
                    sphpos_joint = np.concatenate((sphpos_up_nonover1, sphpos_low_overlap, sphpos_up_overlap, sphpos_up_nonover2), axis=0)
                    SPHmass_cgs_joint = np.concatenate((SPHmass_cgs_up_nonover1, SPHmass_cgs_low_overlap, SPHmass_cgs_up_overlap, SPHmass_cgs_up_nonover2), axis=0)
                    SPHrho_joint = np.concatenate((SPHrho_up_nonover1, SPHrho_low_overlap, SPHrho_low_overlap, SPHrho_up_nonover2), axis=0)
                    f_e_joint = np.concatenate((f_e_up_nonover1,  f_e_low_overlap, f_e_up_overlap, f_e_up_nonover2), axis=0)
                    #f_nHII_joint = np.concatenate((f_nHII_up_nonover1,  f_nHII_low_overlap, f_nHII_up_overlap, f_nHII_up_nonover2), axis=0)
                    #f_nHeII_joint = np.concatenate((f_nHeII_up_nonover1,  f_nHeII_low_overlap, f_nHeII_up_overlap, f_nHeII_up_nonover2), axis=0)
                    #f_nHeIII_joint = np.concatenate((f_nHeIII_up_nonover1,  f_nHeIII_low_overlap, f_nHeIII_up_overlap, f_nHeIII_up_nonover2), axis=0)
                    Smoothlen_joint = np.concatenate((Smoothlen_up_nonover1,  Smoothlen_low_overlap, Smoothlen_up_overlap, Smoothlen_up_nonover2), axis=0)
                #if (xmax > Lbox) or (xmin < 0):
                else:
                    # 检查 random_num_0_2 和 imax 的值
                    print( "LC_length_total1: ", LC_length_total,  "LC_length1",  LC_length)
                    sys.stdout.flush()
                    print("random_num_0_2:", random_num_0_2)
                    sys.stdout.flush()
                    print("imax:", imax)
                    sys.stdout.flush()
                    print("imin:", imin)
                    sys.stdout.flush()
                    # 检查 sphpos 数组的维度和内容
                    print("sphpos shape:", sphpos.shape)
                    sys.stdout.flush()
                    print("sphpos_up.shape:", sphpos_up.shape)
                    sys.stdout.flush()
                    print("sphpos:", sphpos)
                    sys.stdout.flush()
                    print("index length: ", len((sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)))
                    sys.stdout.flush()
                    print("index_selected length: ", len(sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)]))
                    sys.stdout.flush()
                    # 确保 random_num_0_2 和 imax 在合理范围内
                    if random_num_0_2 >= 0 and random_num_0_2 < sphpos.shape[1]:
                        print("random_num_0_2 is within valid range")
                        sys.stdout.flush()
                    else:
                        print("random_num_0_2 is out of valid range")
                        sys.stdout.flush()
                    #使用safe_query_ball_point进行查询
                    indices_low1 = safe_query_ball_point(kdtree_low, sphpos[((sphpos[:, random_num_0_2] >= 0) & (sphpos[:, random_num_0_2] <= imax))])
                    indices_low2 = safe_query_ball_point(kdtree_low, sphpos[((sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= Lbox))])
                    indices_up1 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= 0) & (sphpos_up[:, random_num_0_2] <= imax)])
                    indices_up2 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= imin) & (sphpos_up[:, random_num_0_2] <= Lbox)])

                    # 展平返回的列表
                    indices_low1 = [item for sublist in indices_low1 for item in sublist]
                    indices_low2 = [item for sublist in indices_low2 for item in sublist]
                    indices_up1 = [item for sublist in indices_up1 for item in sublist]
                    indices_up2 = [item for sublist in indices_up2 for item in sublist]

                    # 计算权重
                    weight_up1 = (imax - sphX_up[indices_up1]) / overlap_range if indices_up1 else []
                    weight_low1 = (1.0 - (imax - sphX[indices_low1])) / overlap_range if indices_low1 else []
                    weight_up2 = (sphX_up[indices_up2] - imin) / overlap_range if indices_up2 else []
                    weight_low2= (1.0 - (imax - sphX[indices_low2])) / overlap_range if indices_low2 else []

                    # 对于rest_indices_up也进行相应处理
                    rest_indices_up = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= imax) & (sphpos_up[:, random_num_0_2] <= imin)])
                    rest_indices_up = [item for sublist in rest_indices_up for item in sublist] 
                    sphpos_low_overlap1 = sphpos[indices_low1] ##choose the position of the two BOXes 
                    sphpos_up_overlap1 = sphpos_up[indices_up1]
                    sphpos_low_overlap2 = sphpos[indices_low2] ##choose the position of the two BOXes 
                    sphpos_up_overlap2 = sphpos_up[indices_up2]
                    sphpos_up_nonover = sphpos_up[rest_indices_up]
                    SPHmass_cgs_low_overlap1  = SPHmass_o[indices_low1]*weight_low1*SPHmasstocgs   ##Overlapping particles in lower box 
                    SPHmass_cgs_up_overlap1 = SPHmass_o_up[indices_up1]*weight_up1*SPHmasstocgs ##Overlapping particles in higher box
                    SPHmass_cgs_low_overlap2  = SPHmass_o[indices_low2]*weight_low2*SPHmasstocgs   ##Overlapping particles in lower box 
                    SPHmass_cgs_up_overlap2 = SPHmass_o_up[indices_up2]*weight_up2*SPHmasstocgs ##Overlapping particles in higher box
                    SPHmass_cgs_up_nonover = SPHmass_o_up[rest_indices_up]*SPHmasstocgs  ##Non-overlapping particles in higher box
                    SPHrho_low_overlap1 = SPHrho_low[indices_low1]*weight_low1###density
                    SPHrho_up_overlap1 = SPHrho_up[indices_up1]*weight_up1###density
                    SPHrho_low_overlap2 = SPHrho_low[indices_low2]*weight_low2###density
                    SPHrho_up_overlap2 = SPHrho_up[indices_up2]*weight_up2###density
                    SPHrho_up_nonover = SPHrho_up[rest_indices_up]
                    f_e_low_overlap1 = f_e[indices_low1] 
                    f_e_up_overlap1  = f_e_up[indices_up1] 
                    f_e_low_overlap2 = f_e[indices_low2]
                    f_e_up_overlap2 = f_e_up[indices_up2]
                    f_e_up_nonover  = f_e_up[rest_indices_up]
                    #f_nHII_low_overlap1 = f_nHII[indices_low1] 
                    #f_nHII_up_overlap1  = f_nHII_up[indices_up1] 
                    #f_nHII_low_overlap2 = f_nHII[indices_low2]
                    #f_nHII_up_overlap2 = f_nHII_up[indices_up2]
                    #f_nHII_up_nonover  = f_nHII_up[rest_indices_up]
                    #f_nHeII_low_overlap1 = f_nHeII[indices_low1] 
                    #f_nHeII_up_overlap1  = f_nHeII_up[indices_up1] 
                    #f_nHeII_low_overlap2 = f_nHeII[indices_low2]
                    #f_nHeII_up_overlap2 = f_nHeII_up[indices_up2]
                    #f_nHeII_up_nonover  = f_nHeII_up[rest_indices_up]
                    #f_nHeIII_low_overlap1 = f_nHeIII[indices_low1] 
                    #f_nHeIII_up_overlap1  = f_nHeIII_up[indices_up1] 
                    #f_nHeIII_low_overlap2 = f_nHeIII[indices_low2]
                    #f_nHeIII_up_overlap2 = f_nHeIII_up[indices_up2]
                    #f_nHeIII_up_nonover  = f_nHeIII_up[rest_indices_up]
                    Smoothlen_low_overlap1 = Smoothlen_up[indices_low1] 
                    Smoothlen_up_overlap1 = Smoothlen[indices_up1]
                    Smoothlen_low_overlap2 = Smoothlen[indices_low2]
                    Smoothlen_up_overlap2 = Smoothlen[indices_up2]
                    Smoothlen_up_nonover = Smoothlen_up[rest_indices_up] 
                    sphpos_joint = np.concatenate((sphpos_low_overlap1, sphpos_up_overlap1, sphpos_up_nonover, sphpos_low_overlap2, sphpos_up_overlap2), axis=0)
                    SPHmass_cgs_joint= np.concatenate((SPHmass_cgs_low_overlap1, SPHmass_cgs_up_overlap1, SPHmass_cgs_up_nonover, SPHmass_cgs_low_overlap2, SPHmass_cgs_up_overlap2), axis=0)
                    SPHrho_joint = np.concatenate((SPHrho_low_overlap1, SPHrho_up_overlap1, SPHrho_up_nonover, SPHrho_low_overlap2, SPHrho_up_overlap2), axis=0)
                    #f_nHII_joint = np.concatenate((f_nHII_low_overlap1, f_nHII_up_overlap1, f_nHII_up_nonover, f_nHII_low_overlap2, f_nHII_up_overlap2), axis=0)
                    #f_nHeII_joint = np.concatenate((f_nHeII_low_overlap1, f_nHeII_up_overlap1, f_nHeII_up_nonover, f_nHeII_low_overlap2, f_nHeII_up_overlap2), axis=0)
                    #f_nHeIII_joint = np.concatenate((f_nHeIII_low_overlap1, f_nHeIII_up_overlap1, f_nHeIII_up_nonover, f_nHeIII_low_overlap2, f_nHeIII_up_overlap2), axis=0)
                    f_e_joint = np.concatenate((f_e_low_overlap1, f_e_up_overlap1, f_e_up_nonover, f_e_low_overlap2, f_e_up_overlap2), axis=0)
                    Smoothlen_joint = np.concatenate((Smoothlen_low_overlap1, Smoothlen_up_overlap1, Smoothlen_up_nonover, Smoothlen_low_overlap2, Smoothlen_up_overlap2), axis=0)
                sphpos_joint_tot.append(sphpos_joint)
                SPHmass_cgs_joint_tot.append(SPHmass_cgs_joint)
                SPHrho_joint_tot.append(SPHrho_joint)
                f_e_joint_tot.append(f_e_joint)
                #f_nHII_joint_tot.append(f_nHII_joint)
                #f_nHeII_joint_tot.append(f_nHeII_joint)
                #f_nHeIII_joint_tot.append(f_nHeIII_joint)
                Smoothlen_joint_tot.append(Smoothlen_joint)
                #print("sphpos_joint_tot", sphpos_joint_tot)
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

        total_tasks = LC_num * n_bins
        tasks_per_process = total_tasks // size
        start_task = rank * tasks_per_process
        if rank == size - 1:  # Last rank
            end_task = total_tasks
        else:
            end_task = start_task + tasks_per_process

        results = []

        # 分配任务给每个进程
        for task in range(start_task, end_task):
            k = task // n_bins
            i = task % n_bins
            result = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos_joint_tot[k], h_smooth_max, Lbox, SPHmass_cgs_joint_tot[k], f_e_joint_tot[k], mp, Smoothlen_joint_tot[k])
            results.append(result)

        # 汇总所有结果
        all_results = comm.gather(results, root=0)
        comm.Barrier()
        if rank == 0:  # 主进程
            flattened_results = [item for sublist in all_results for item in sublist]
            ne_LC_shifted = np.zeros((LC_num, n_bins))
            for task, result in enumerate(flattened_results):
                k = task // n_bins
                i = task % n_bins
                ne_LC_shifted[k][i] = result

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
        X_Bound_shift += L/(m*(random_num_0_2 != 0) + np.sign(m)*(random_num_0_2 == 0))
        Y_Bound_shift += L/(n*(random_num_0_2 != 1) + np.sign(n)*(random_num_0_2 == 1))
        Z_Bound_shift += L/(o*(random_num_0_2 != 2) + np.sign(o)*(random_num_0_2 == 2))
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
        print("After update: LC_length_total =", LC_length_total)
        print("LC_length =", LC_length)
        sys.stdout.flush()
        D_C_up = comoving_distance(z_up)
        D_C = comoving_distance(z_temp)
        print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total, "LC_length",  LC_length)
        sys.stdout.flush()
        z_temp,_ = find_redshift_and_scale_factor(LC_length_total)
        D_C = comoving_distance(z_temp)
        sys.stdout.flush()
        z_temp_tot.append(z_temp)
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
    if (z_temp >= z_max):
        break
ne_LC_shifted_tot_stack = np.stack(ne_LC_shifted_tot)
DM_IGM_LC_tot_stack = np.stack(DM_IGM_LC_tot)
z_list_tot = np.array(z_list_tot)
a_list_tot = np.array(a_list_tot)
Box_num = ne_LC_shifted_tot_stack.shape[0]
del data
print("Finish the DM_IGM calucalte part")

print("#################################################")
print("Start storing results")
sys.stdout.flush()
filename = 'DM_calculate_2_skip_LC_num_2.hdf5'
if os.path.exists(filename):
    os.remove(filename)
f = h5py.File(filename, "w")
# 在文件中创建数据集、组等等
f.create_dataset('Distance', (Box_num, n_bins), data = Bin_centers_shifted_tot)
f.create_dataset('Redshift', (Box_num, n_bins+1), data = z_list_tot)
f.create_dataset('dz', (Box_num, n_bins), data = dz_tot)
f.create_dataset('Scale_factor', (Box_num, n_bins+1), data = a_list_tot)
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
f.close()
end_time = time.time()  # 记录程序结束时间
run_time = end_time - start_time  # 计算程序运行时间，单位为秒
print(f"程序总运行时间为：{run_time/3600:.2f}小时 ")
print("Fnished all")
sys.stdout.flush()