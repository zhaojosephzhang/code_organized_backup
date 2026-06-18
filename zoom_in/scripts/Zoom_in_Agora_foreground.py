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
from math import sin, cos, tan, atan
import time
import warnings
import sys
import os
from numpy import array, sqrt, sin, cos, tan
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tqdm import tqdm
import time
from scipy.spatial.transform import Rotation
from math import atan2, degrees
from scipy.stats import lognorm
from joblib import Parallel, delayed
import multiprocessing
from scipy.integrate import quad
from scipy.optimize import root_scalar
font = {
    'family': 'serif',
    'size': 16
}

##################################
storage_path = "/sqfs/work/hp230089/z6b340/results/Agora_figure_test"
# 检查目录是否存在，如果不存在则创建目录
if not os.path.exists(storage_path):
    os.makedirs(storage_path)
    print(f"Directory {storage_path} created.")
else:
    print(f"Directory {storage_path} already exists.")
File_Name = ["AGORA"]
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24
MsunTog = 1.988*10**33
Mpctokpc = 1e3
MsunTog = 1.988*10**33
# 宇宙学参数
Omega_m = 0.272  # 物质密度参数
Omega_Lambda = 0.728 # 暗能量密度参数
H_0 = 70.2  # 哈勃常数，单位为 km/s/Mpc
c = 299792.458  # 光速，单位为 km/s
from astropy.cosmology import Planck18 as cosmo
H0 = cosmo.H0
#print(H_mass_frac, He_mass_frac)
#c = 2.998*10**10     
#me = 9.109*10**(-28)
#mp = 1.67262192369*10**(-24)
f_IGM =  0.65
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
plt.xlabel(r"$q_{xy}$")
plt.ylabel(r"$F_{xy}$")

import numpy as np
from scipy.optimize import root_scalar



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

def f_y(c):
    W = np.log(1+c) - c/(1+c)
    return W
    
def Modified_NFW(r, r_200, M_200):
    f_b = 0.75
    h = 0.67
    rho_c = 9.2*1e-30*(1/(1.988*10**33))*(3.085*10**24)**3
    alpha = 2
    y0 = 2
    c = 4.67*(M_200/10**14/h**-1)**(-0.11)
    y = c*(r/r_200)
    rho_0 = (200*rho_c/3)*c**3/f_y(c)
    rho = f_b*rho_0/(y**(1-alpha)*(y0+y)**(2+alpha))
    return rho

def NFW(r, r_200, M_200):
    f_b = 0.75
    h = 0.67
    rho_c = 9.2*1e-30*(1/(1.988*10**33))*(3.085*10**24)**3
    c = 4.67*(M_200/10**14/h**-1)**(-0.11)
    y = c*(r/r_200)
    rho_0 = (200*rho_c/3)*c**3/f_y(c)
    rho = f_b*rho_0/(y*(1+y**2))
    return rho

def Modified_NFW(r, r_200, M_200, y0, alpha):
    f_b = 0.75
    h = 0.674
    rho_c = 8.62*1e-30*(1/(1.988*10**33))*(3.085*10**24)**3
    c = 4.67*(M_200/(10**14*h**-1))**(-0.11)
    y = c*(r/r_200)
    rho_0 = (200*rho_c/3)*c**3/f_y(c)
    rho = f_b*rho_0/(y**(1-alpha)*(y0+y)**(2+alpha))
    return rho

def NFW(r, r_200, M_200):
    #f_b = 0.34
    f_b = 0.75
    h = 0.674
    rho_c = 8.62*1e-30*(1/(1.988*10**33))*(3.085*10**24)**3
    c = 4.67*(M_200/(10**14*h**-1))**(-0.11)
    y = c*(r/r_200)
    rho_0 = (200*rho_c/3)*c**3/f_y(c)
    #print("rh_0=%e" %rho_0)
    #print("c=%e" %c)
    #print("rho_c=%e" %rho_c)
    rho = f_b*rho_0/(y*(1+y**2))
    return rho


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
def calculate_error_bands(data):
    """
    计算上下两条曲线作为误差范围。

    参数：
    data (numpy.ndarray): 数据数组。

    返回：
    (numpy.ndarray, numpy.ndarray): 返回上限曲线和下限曲线。
    """
    # 在对数空间中计算 percentiles
    data[data == 0] = np.nan
    log_data = np.log(data)

    # 计算上下限
    percentiles = [16, 84]  # 16th and 84th percentiles
    percentile_values = np.nanpercentile(log_data, percentiles, axis=0)

    # 上下限曲线
    lower_bound_curve = percentile_values[0]
    upper_bound_curve = percentile_values[1]

    return np.exp(lower_bound_curve), np.exp(upper_bound_curve)


def log_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    log_mean = np.nanmean(np.log(arr), axis=0)
    return np.exp(log_mean)

def linear_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    linear_mean = np.nanmean(arr, axis=0)
    return linear_mean

def median_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    median = np.nanmedian(arr, axis=0)
    return median
fig, ax = plt.subplots(figsize=(10, 6))

def process_particle(i, center, h_smooth, los_vecs, bin_centers, bin_edges, bin_volumes, sphmass_halo_within, f_e_within, MpcTocm, mp):
    results = []
    line_idx = find_los_through_sphere(center, los_vecs, h_smooth)
    for x in line_idx:
        phi = np.arctan2(los_vecs[x][1], los_vecs[x][0])
        Rz = rotation_matrix(-phi, 2)
        line_xz = los_vecs[x] @ Rz
        theta = np.arctan2(line_xz[2], line_xz[0])
        Ry = rotation_matrix(theta, 1)
        line_x = line_xz @ Ry
        sphere_center_rot = center @ Rz @ Ry
        xc, yc, zc = sphere_center_rot
        x1 = xc - np.sqrt(h_smooth**2 - yc**2 - zc**2)
        x2 = xc + np.sqrt(h_smooth**2 - yc**2 - zc**2)
        bin_idx1 = bin_idx2 = 0
        bin_idx = []
        if (x1 > 0) & (los_length > x2 > 0):
            bin_idx1 = np.digitize(x1, bin_centers) - 1
            bin_idx2 = np.digitize(x2, bin_centers) - 1
        elif (los_length > x1 > 0) & (x2 >= los_length):
            bin_idx1 = np.digitize(x1, bin_centers) - 1
            bin_idx2 = np.digitize(los_length, bin_centers) - 1
        elif (x1 <= 0) & (los_length > x2 >= 0):
            bin_idx1 = np.digitize(0, bin_centers) - 1
            bin_idx2 = np.digitize(x2, bin_centers) - 1
        elif (x1 <= 0) & (x2 >= los_length):
            bin_idx1 = np.digitize(0, bin_edges) - 1
            bin_idx2 = np.digitize(los_length, bin_edges) - 1

        bin_idx = [m for m in range(bin_idx1, bin_idx2)]
        if not bin_idx:
            continue
        else:
            bin_centers_within = np.expand_dims(bin_centers[bin_idx], axis=1)
            y_z = np.zeros([2, len(bin_centers_within)])
            bin_centers_within = np.insert(bin_centers_within, 1, y_z, axis=1)
            binc_partc_dist = np.linalg.norm(bin_centers_within - sphere_center_rot, axis=1)
            weight_within = np.array(list(map(lambda x: M6(x * MpcTocm, 0, h_smooth * MpcTocm, 3), binc_partc_dist)))
            n_e_contribution = sphmass_halo_within[i] * sphmass_halo_within[i] * f_e_within[i] * weight_within / mp / bin_volumes[bin_idx]
            n_e1_contribution = sphmass_halo_within[i] * f_e_within[i] * weight_within / mp
            results.append((x, bin_idx, n_e_contribution, n_e1_contribution))
    return results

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
    ###############################L50

#snapfile = [["/home/zhaozhang/local/zoom-in/Field_data/snapshot_050","/home/zhaozhang/local/zoom-in/Field_data/groups_050/sub_050"]]
snapfile = [["/sqfs/work/hp230089/z6b340/Data/Zoom_in/snapshot_304/snapshot_304", "/sqfs/work/hp230089/z6b340/Data/Zoom_in/snapshot_304/groups_304/sub_304"]]
# set alias name
alias_snap = {
    "rho": "PartType0/Density",
    "u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates",
    "dmpos": "PartType1/Coordinates",
    "starpos": "PartType4/Coordinates",
    "smoothlen": "PartType0/SmoothingLength"
}

alias_frac = {    
    "n_HI": "PartType0/HI",
    "n_HII": "PartType0/HII",
    #'n_DI': "PartType0/DI",
    #'n_DII': "PartType0/DII",
    "n_e": "PartType0/ElectronAbundance",
    "n_HeI": "PartType0/HeI",
    "n_HeII": "PartType0/HeII",
    "n_HeIII": "PartType0/HeIII",
    #"n_H2I": "PartType0/H2I",
    #"n_H2II": "PartType0/H2II",
    
 }

alias_T = {
     "T": "PartType0/Temperature"
}  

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
    "subhalopos": "Subhalo/SubhaloPos",
    "subhalomass": "Subhalo/SubhaloMass",
    #"subhaloGrNr": "Subhalo/SubhaloGrNr",
    #"subhaloparent": "Subhalo/SubhaloParent",
    #"subhalolen" : "Subhalo/SubhaloLen"
    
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
Xbins = np.linspace(-2, 1, num=20)
Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2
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
    for key in alias_fof.keys():
        data[i][key] = np.empty((0, 3))
    for key in alias_subfind.keys():
        data[i][key] = np.empty((0, 3))
# load header, particle and halo data
Boxsize = []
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
    h = f["Header"].attrs["HubbleParam"]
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
    Boxsize.append(f["Header"].attrs["BoxSize"])
    print("Total number of particles: {}".format(NumPart_Total))
    nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
    SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
    f.close()
    # load particle data
    for j in range(nfile):
        if nfile == 1:
            fname = "{}.hdf5".format(snapfile[i][0])
        else:
            fname = "{}.{}.hdf5".format(snapfile[i][0], j)
        f = h5py.File(fname, "r")

        NumPart_ThisFile = f["Header"].attrs["NumPart_ThisFile"]
        print("\nreading {}th file.".format(j))
        print("Number of particles in this file: {}".format(NumPart_ThisFile))
        for key in alias_snap.keys():
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_snap[key]].attrs["a_scaling"], f[alias_snap[key]].attrs["h_scaling"]))
                sys.stdout.flush()
            except: 
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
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
    try:
        fname = "{}.hdf5".format(snapfile[i][1])
        f = h5py.File(fname, "r")
    except:
        fname = "{}.0.hdf5".format(snapfile[i][1])
        f = h5py.File(fname, "r")
    nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    f.close()
    for j in range(nfile):
        if nfile == 1:
            fname = "{}.hdf5".format(snapfile[i][1])
        else:
            fname = "{}.{}.hdf5".format(snapfile[i][1], j)
        f = h5py.File(fname, "r")
        for key in alias_fof.keys():
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_fof[key]].attrs["a_scaling"], f[alias_fof[key]].attrs["h_scaling"]))
                sys.stdout.flush()
            except: 
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
                sys.stdout.flush()
            array = np.array(f[alias_fof[key]])
            try:
                array *= a**f[alias_fof[key]].attrs["a_scaling"]
                array *= h**f[alias_fof[key]].attrs["h_scaling"]
            except:
                if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
                    print(a_scaling[key], a_scaling[key], key)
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
            del array
        for key in alias_subfind.keys():
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_subfind[key]].attrs["a_scaling"], f[alias_subfind[key]].attrs["h_scaling"]))
                sys.stdout.flush()
            except: 
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
                sys.stdout.flush()
            array = np.array(f[alias_subfind[key]])
            try:
                array *= a**f[alias_fof[key]].attrs["a_scaling"]
                array *= h**f[alias_fof[key]].attrs["h_scaling"]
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
            del array
        f.close()



def comoving_distance(z):
    integrand = lambda zp: 1.0 / np.sqrt(Omega_m * (1.0+zp)**3 + Omega_Lambda)
    integral, _ = quad(integrand, 0, z)
    return c/H_0 * integral

def scale_factor(z):
    return 1.0 / (1.0 + z)

def log_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    log_mean = np.nanmean(np.log(arr), axis=0)
    return np.exp(log_mean)

def linear_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    linear_mean = np.nanmean(arr, axis=0)
    return linear_mean

def median_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    median = np.nanmedian(arr, axis=0)
    return median

def calculate_error_bands(data):
    """
    计算上下两条曲线作为误差范围。

    参数：
    data (numpy.ndarray): 数据数组。

    返回：
    (numpy.ndarray, numpy.ndarray): 返回上限曲线和下限曲线。
    """
    # 在对数空间中计算 percentiles
    data[data == 0] = np.nan
    log_data = np.log(data)

    # 计算上下限
    percentiles = [16, 84]  # 16th and 84th percentiles
    percentile_values = np.nanpercentile(log_data, percentiles, axis=0)

    # 上下限曲线
    lower_bound_curve = percentile_values[0]
    upper_bound_curve = percentile_values[1]

    return np.exp(lower_bound_curve), np.exp(upper_bound_curve)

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
def find_particles_within_RV_sph(pos, halo_center, RV, Lbox):
    halo_center = np.mod(halo_center, Lbox)
    pos = np.array(pos)
    halo_center = np.array(halo_center)
    tree = cKDTree(pos, boxsize=Lbox)
    idx = tree.query_ball_point(halo_center, RV)
    dist = np.sqrt(np.sum((pos[idx] - halo_center)**2, axis=1))
    crossings = pos[idx] - halo_center
    crossings = np.mod(crossings + Lbox/2, Lbox) - Lbox/2
    crossing_dist = np.sqrt(np.sum((crossings)**2, axis=1))
    mask = crossing_dist < dist
    idx = np.array(idx)
    idx[mask] = idx[mask] + len(pos)
    dist[mask] = crossing_dist[mask]
    return idx, dist

# Function to plot the halo maps
def get_top_n_halos(haloinfo_data, n=1, Haloidx = "halo_AGORA"):
    top_halos = {}
    halo_masses = []
    halomass =  haloinfo_data['halomass'][0]
    halo_mv = haloinfo_data['haloMV'][0]
    halo_rv = haloinfo_data['haloRV'][0]
    halo_center =haloinfo_data['halopos'][0]
    halo_masses.append((Haloidx, halomass, halo_mv, halo_rv, halo_center))
    halo_masses.sort(key=lambda x: x[1], reverse=True)
    top_halo_keys = halo_masses[:n]
    for key, halomass, halo_mv, halo_rv, halo_center in top_halo_keys:
        top_halos[key] = {
            'Halomass': halomass,
            'Halo_MV': halo_mv,
            'Halo_RV': halo_rv,
            'halo_center': halo_center,
            'sphpos': haloinfo_data['sphpos'][()],
            'sphmass': haloinfo_data['sphmass'][()],
            'smoothlen': haloinfo_data['smoothlen'][()],
            'f_e': haloinfo_data['n_HI'][()] + 0.5*haloinfo_data['n_HeI'][()]
        }
    return top_halos
def calculate_column_density(halo, Lbox, grid_size=100, z_grid_size=10, process_id=0, process_n_jobs=5, axis=2):
    HaloRV = halo['Halo_RV']
    halo_center = halo['halo_center']
    sphpos = halo['sphpos']
    print(f"len_sphpos: {len(sphpos)}")
    sys.stdout.flush()
    sphmass = halo['sphmass'] * SPHmasstocgs
    smoothlen = halo['smoothlen']
    f_e = halo["f_e"]
    h_smooth_max = np.max(smoothlen)
    column_density_map = np.zeros((grid_size, grid_size))
    bin_size = 2 * HaloRV / grid_size

    if axis == 0:
        x_bins = np.linspace(halo_center[1] - 2 * HaloRV, halo_center[1] + 2 * HaloRV, grid_size)
        y_bins = np.linspace(halo_center[2] - 2 * HaloRV, halo_center[2] + 2 * HaloRV, grid_size)
        z_bins = np.linspace(halo_center[0] - 2 * HaloRV, halo_center[0] + 2 * HaloRV, z_grid_size)
    elif axis == 1:
        x_bins = np.linspace(halo_center[0] - 2 * HaloRV, halo_center[0] + 2 * HaloRV, grid_size)
        y_bins = np.linspace(halo_center[2] - 2 * HaloRV, halo_center[2] + 2 * HaloRV, grid_size)
        z_bins = np.linspace(halo_center[1] - 2 * HaloRV, halo_center[1] + 2 * HaloRV, z_grid_size)
    else:
        x_bins = np.linspace(halo_center[0] - 2 * HaloRV, halo_center[0] + 2 * HaloRV, grid_size)
        y_bins = np.linspace(halo_center[1] - 2 * HaloRV, halo_center[1] + 2 * HaloRV, grid_size)
        z_bins = np.linspace(halo_center[2] - 2 * HaloRV, halo_center[2] + 2 * HaloRV, z_grid_size)

    Bin_edges_shifted = np.linspace(0, 4 * HaloRV, z_grid_size)
    z_list = np.array([find_redshift_and_scale_factor(dC)[0] for dC in Bin_edges_shifted])
    z_center = (z_list[1:] + z_list[:-1]) / 2
    dz = z_list[1:] - z_list[:-1]
    c = 299792.458  # 光速，单位为 km/s
    H_0 = 67.66  # 哈勃常数，单位为 km/s/Mpc
    Omega_0 = 0.31  # 物质密度参数
    Omega_Lambda = 0.69  # 暗能量密度参数

    def calculate_los_density(i, j, x, y):
        ne_LC_shifted = np.zeros(z_grid_size)
        for k, z in enumerate(z_bins):
            LOS_origin = [x, y, z]
            LOS_shifted = LOS_origin
            idx_LC, dist_LC = find_particles_within_RV_sph(sphpos, LOS_shifted, h_smooth_max, Lbox)
            for m in range(len(idx_LC)):
                if idx_LC[m] >= len(sphpos):
                    idx_LC[m] = idx_LC[m] - len(sphpos)
                if dist_LC[m] >= smoothlen[idx_LC[m]]:
                    continue
                else:
                    weight = M6(dist_LC[m] * MpcTocm, 0, smoothlen[idx_LC[m]] * MpcTocm, 3)
                    ne_LC_shifted[k] += sphmass[idx_LC[m]] * f_e[idx_LC[m]] / 1.67e-24 * weight
        DM = np.zeros(z_grid_size - 1)
        DM[0] = c / H_0 * ne_LC_shifted[0] * (1 + z_center[0]) * dz[0] / np.sqrt(Omega_0 * (1 + z_center[0]) ** 3 + Omega_Lambda) * 1e6
        for k in range(1, z_grid_size - 1):
            DM[k] = DM[k - 1] + c / H_0 * ne_LC_shifted[k] * dz[k] / np.sqrt(Omega_0 * (1 + z_center[k]) ** 3 + Omega_Lambda) * 1e6

        return i, j, DM[-1]

    total_iterations = grid_size * grid_size
    start_time = time.time()

    #with tqdm(total=total_iterations, desc=f"Process {process_id}") as pbar:
    #    results = Parallel(n_jobs=process_n_jobs, timeout=18000)(delayed(calculate_los_density)(i, j, x, y) for i, x in enumerate(x_bins) for j, y in enumerate(y_bins))
    #    pbar.update()

    with tqdm(total=total_iterations, desc=f"Process {process_id}") as pbar:
        results = []
        for i in range(0, total_iterations, process_n_jobs):
            batch_results = Parallel(n_jobs=process_n_jobs, timeout=360000)(
                delayed(calculate_los_density)(i // grid_size, i % grid_size, x_bins[i // grid_size], y_bins[i % grid_size])
                for i in range(i, min(i + process_n_jobs, total_iterations))
            )
            results.extend(batch_results)
            pbar.update(len(batch_results))

    for i, j, density in results:
        column_density_map[i, j] = density

    total_time = time.time() - start_time
    print(f"Process {process_id} - Total execution time: {total_time:.2f} seconds")

    return column_density_map, x_bins, y_bins

def calculate_DM_from_column_density(column_density_map, halo_center, HaloRV, grid_size):
    x_bins = np.linspace(halo_center[0] - 2 * HaloRV, halo_center[0] + 2 * HaloRV, grid_size)
    y_bins = np.linspace(halo_center[1] - 2 * HaloRV, halo_center[1] + 2 * HaloRV, grid_size)

    b_values = []
    DM_values = []
    
    for i, x in enumerate(x_bins):
        for j, y in enumerate(y_bins):
            b = np.sqrt((x - halo_center[0]) ** 2 + (y - halo_center[1]) ** 2)
            b_values.append(b)
            DM_values.append(column_density_map[i, j])

    b_values = np.array(b_values)
    DM_values = np.array(DM_values)

    # Bin the b values and calculate the DM scatter within each bin
    bin_edges = np.linspace(0, 2 * HaloRV, grid_size // 2)
    binned_DM = [[] for _ in range(len(bin_edges) - 1)]

    for b, DM in zip(b_values, DM_values):
        bin_index = np.digitize(b, bin_edges) - 1
        if 0 <= bin_index < len(binned_DM):
            binned_DM[bin_index].append(DM)

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2*1e3   #kpc
    mean_DM = [log_mean_without_zeros(np.array(DM)) if len(DM) > 0 else 0 for DM in binned_DM]
    std_DM = [np.std(np.array(DM)) if len(DM) > 0 else 0 for DM in binned_DM]
    median_DM = [median_without_zeros(np.array(DM)) if len(DM) > 0 else 0 for DM in binned_DM]
    lower_bound = []
    upper_bound = []

    for DM in binned_DM:
        if len(DM) > 0:
            lb, ub = calculate_error_bands(np.array(DM))
            lower_bound.append(lb)
            upper_bound.append(ub)
        else:
            lower_bound.append(0)
            upper_bound.append(0)

    return bin_centers, mean_DM, median_DM, lower_bound, upper_bound


def save_to_hdf5(file_path, column_density_map, bin_centers, mean_DM, median_DM, lower_bound, upper_bound, halo):
    with h5py.File(file_path, 'w') as f:
        f.create_dataset('column_density_map', data=column_density_map)
        f.create_dataset('bin_centers', data=bin_centers)
        f.create_dataset('mean_DM', data=mean_DM)
        f.create_dataset('median_DM', data=median_DM)
        f.create_dataset('lower_bound', data=lower_bound)
        f.create_dataset('upper_bound', data=upper_bound)

        # Set attributes
        f.attrs['halomass'] = halo['Halomass']
        f.attrs['HaloMV'] = halo['Halo_MV']
        f.attrs['HaloRV'] = halo['Halo_RV']

        
def process_halo(halo_key, halo, save_path, Lbox=100, AGN_info="n", process_id=0, process_n_jobs=5):
    halomass = halo['Halomass'] * 1e10
    log_halomass = np.log10(halomass)
    HaloRV = halo['Halo_RV'] * 1e3  # Convert HaloRV to kpc
    print(f"HaloRV: {HaloRV}")
    column_density_map, x_bins, y_bins = calculate_column_density(halo, Lbox, 100, 30, process_id, process_n_jobs)
    halo_index = halo_key.replace('halo_', '')
    log_column_density_map = np.log10(column_density_map + 1e-10)
    # Plot and save column density map
    extent = [x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]]
    plt.imshow(log_column_density_map, cmap='viridis', origin='lower', extent=extent)
    cbar = plt.colorbar()
    cbar.set_label('log$_{10}$ DM [pc cm$^{-3}$]', fontsize=15)
    cbar.ax.tick_params(labelsize=13)
    plt.title(rf'Halo {halo_index} (Mass: $10^{{{log_halomass:.1f}}}$ $\mathrm{{M}}_{{\odot}}$, {Lbox} Mpc, {AGN_info})')
    plt.xlabel('X [Mpc]', fontsize=15)
    plt.ylabel('Y [Mpc]', fontsize=15)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.show()
    plt.savefig(f'{save_path}/{halo_index}_{Lbox}_{AGN_info}_DM_map_60.png')
    plt.close()
    

    # Calculate DM-b relation
    bin_centers, mean_DM, median_DM, lower_bound, upper_bound = calculate_DM_from_column_density(
        column_density_map, halo['halo_center'], halo['Halo_RV'], 100)
    
    # Plot and save DM-b relation
    plt.plot(bin_centers, mean_DM, '-', label='Log Mean Curve')
    plt.plot(bin_centers, median_DM, '--', label='Median Curve')
    plt.fill_between(bin_centers, lower_bound, upper_bound, color='gray', alpha=0.3, label='3-$\sigma$ Error bands')
    plt.axvline(x=HaloRV, color='r', linestyle='--', label=f'HaloRV: {HaloRV:.1f} kpc')
    plt.title(f'Halo {halo_index} - DM-b Relation')
    plt.xlabel('b [kpc]', fontsize=15)
    plt.ylabel('DM [pc cm$^{-3}$]', fontsize=15)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.legend(loc='best', bbox_transform=plt.gcf().transFigure, fontsize='small')  # 自动寻找空白区域
    plt.yscale("log")
    plt.savefig(f'{save_path}/{halo_index}_{Lbox}_{AGN_info}_dm_b_relation.png')
    plt.show()
    plt.close()

    # Save to HDF5
    file_path = f'{storage_path}/DM_map_Halo{halo_index}_{Lbox}_{AGN_info}.h5'
    save_to_hdf5(file_path, column_density_map, bin_centers, mean_DM, median_DM, lower_bound, upper_bound, halo)



def plot_halo_maps(halo_data, save_path, Lbox=500, AGN_info="n"):
    num_cores = multiprocessing.cpu_count() 
    process_id = 0
    for halo_key, halo in halo_data.items():
        process_halo(halo_key, halo, save_path, Lbox, AGN_info, process_id, num_cores)
        process_id += 1
    

        
top_halos_AGORA = get_top_n_halos(data[0])
num_cores = multiprocessing.cpu_count() 
print(f"num_cores: {num_cores}")
sys.stdout.flush()

plot_halo_maps(top_halos_AGORA, storage_path, 60, "f")
