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
import gc

font = {
    'family': 'serif',
    'size': 16
}
##################################
File_Name = ["GalCluster"]
storage_path = f"/sqfs/work/hp240141/z6b340/results/Zoom_in/{File_Name[0]}_figure"
if not os.path.exists(storage_path):
    os.makedirs(storage_path)
center_opt = True
if center_opt:
    opt = ""
    los_length = 2
    n_bins = 2000 ####Bin number of LC in 1 box
    Rd = 3
else:
    opt = "_off"
    los_length = 2
    n_bins = 2000 ####Bin number of LC in 1 box
    Rd = 3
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
from astropy.constants import G, c, m_e, m_p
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
    idx[mask] = idx[mask]
    dist[mask] = crossing_dist[mask]

    return idx, dist

def find_particles_within_RV_sph(pos, halo_center, RV, Lbox):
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
            gas_density_contribution = sphmass_halo_within[i] * weight_within / bin_volumes[bin_idx]
            n_e1_contribution = sphmass_halo_within[i] * f_e_within[i] * weight_within / mp
            results.append((x, bin_idx, gas_density_contribution, n_e1_contribution))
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
#snapfile = [["/home/zhaozhang/local/zoom-in/snapshot_304/snapshot_304","/home/zhaozhang/local/zoom-in/snapshot_304/groups_304/sub_304"]]

if File_Name[0] == "Dwarf":
    snapfile = [["/sqfs/work/hp240141/z6b340/Data/Zoom_in/halo1858/snapshot_188","/sqfs/work/hp240141/z6b340/Data/Zoom_in/halo1858/fof_subhalo_tab_188"]]
elif File_Name[0] == "AGORA":
    snapfile = [["/sqfs/work/hp240141/z6b340/Data/Zoom_in/snapshot_304/snapshot_304","/sqfs/work/hp240141/z6b340/Data/Zoom_in//snapshot_304/groups_304/sub_304"]]
else:
    snapfile = [["/sqfs/work/hp240141/z6b340/Data/Zoom_in/GalCluster/snapshot_050","/sqfs/work/hp240141/z6b340/Data/Zoom_in/GalCluster/groups_050/sub_050"]]

# set alias name
alias_snap = {
    "rho": "PartType0/Density",
    "u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates",
    "dmpos": "PartType1/Coordinates",
    "starpos": "PartType4/Coordinates",
    "smoothlen": "PartType0/SmoothingLength",
    "sphID": "PartType0/ParticleIDs",
    "dmID": "PartType1/ParticleIDs",
    "starID": "PartType4/ParticleIDs",
    "bhID": "PartType5/ParticleIDs"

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
    "starmass": 4,
    "bhmass": 5
}

alias_fof = {
    "halomass": "Group/GroupMass",
    "halopos": "Group/GroupPos",
    "halonum": "Group/GroupNsubs",
    "halo0": "Group/GroupFirstSub",
    "halolen": "Group/GroupLen",
    "haloRV" : "Group/Group_R_Crit200",
    "haloMV": "Group/Group_M_Crit200",
    #"GroupMassType": "Group/GroupMassType",
    #"halo_offset": "Group/GroupOffset",
    "GroupID": "IDs/PID "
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
    "bhpos": "1",
    "smoothlen": "1",
    "T": "0",
    "sphmass": "0",
    "dmmass": "0",
    "starmass": "0",
    "bhmass": "0",
    "bhMdot": "0",
    "halopos": "1",
    "halomass": "0",
    "halolen": "0",
    "halonum": "0",
    "halo0": "0",
    "subhalopos": "1",
    "subhalomass": "0",
    "subhalBHMmax": "0",
    #"subhalolen" : "0",
    "haloRV" : "1",
    "haloMV": "0",
    "halobhM": "0",
    "GroupID": "0",
    "Groupmasstype": "0",
    "sphID": "0",
    "dmID": "0",
    "starID": "0",
    "bhID": "0"

    
}

h_scaling = {
    "rho": "2",
    "u": "0",
    "sphpos": "-1",
    "dmpos": "-1",
    "starpos": "-1",
    "bhpos": "-1",
    "smoothlen": "-1",
    "T": "0",
    "sphmass": "-1",
    "dmmass": "-1",
    "starmass": "-1",
    "bhmass": "-1",
    "bhMdot": "0",
    "halopos": "-1",
    "halolen": "0",
    "halonum": "0",
    "halo0": "0",
    "subhalopos": "-1",
    "subhalomass": "0",
    "subhalBHMmax": "0",
    #"subhalolen" : "0",
    "haloRV" : "-1",
    "halomass": "-1",
    "haloMV": "-1",
    "halobhM": "-1",
    "Groupmasstype": "-1",
    "GroupID": "0",
    "sphID": "0",
    "dmID": "0",
    "starID": "0",
    "bhID": "0"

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
    try:
        for key in alias_Mdot.keys():
            data[i][key] = np.empty((0, 3))
    except:
        pass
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
    try:
        h = f["Header"].attrs["HubbleParam"]
        Omega_0 = f["Header"].attrs["Omega0"]
        OmegaLambda = f["Header"].attrs["OmegaLambda"]
    except:
        h = f["Parameters"].attrs["HubbleParam"]
        Omega_0 = f["Parameters"].attrs["Omega0"]
        OmegaLambda = f["Parameters"].attrs["OmegaLambda"]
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
    boxsize = f["Header"].attrs["BoxSize"]
    Boxsize.append(boxsize)
    print("Total number of particles: {}".format(NumPart_Total))
    try:
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    except:
        try:
            nfile = f["Header"].attrs["NumFiles"]
        except:
            nfile = 1
    
    try:
        SPHlengthtocm = f['Units'].attrs["UnitLength_in_cm"]
        SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
        SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
    except:
        SPHlengthtocm = f['Parameters'].attrs["UnitLength_in_cm"]
        SPHmasstocgs = f['Parameters'].attrs["UnitMass_in_g"]
        SPHdensitytocgs = SPHmasstocgs/SPHlengthtocm**3
        
    #SPHmasstocgs = f['Parameters'].attrs["UnitMass_in_g"]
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
        try:    
            for key in alias_Mdot.keys():
                print("loading {}.\n\tmultipling by a^0 h^-0 to get physical value".format(key))
                    # load particle mass from particle data
                sys.stdout.flush()
                array = np.array(f["{}".format(alias_Mdot[key])])
                data[i][key] = np.append(data[i][key], array)
                del array
        except:
            pass
        for key in alias_mass.keys():
            try:
                try:
                    print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_subfind[key]].attrs["a_scaling"], f[alias_subfind[key]].attrs["h_scaling"]))
                    sys.stdout.flush()
                except: 
                    print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
                    sys.stdout.flush()
                if MassTable[alias_mass[key]] == 0:
                    # load particle mass from particle data
                    array = np.array(f["PartType{}/Masses".format(alias_mass[key])])
                    try:
                        array *= a**f[alias_fof[key]].attrs["a_scaling"]
                        array *= h**f[alias_fof[key]].attrs["h_scaling"]
                    except:
                        if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
                            array = array
                        else:
                            array *= a**int(a_scaling[key])
                            array *= h**int(h_scaling[key])
                    data[i][key] = np.append(data[i][key], array)
                else:
                    array = np.full(
                        NumPart_ThisFile[alias_mass[key]], MassTable[alias_mass[key]])
                    try:
                        array *= a**f[alias_fof[key]].attrs["a_scaling"]
                        array *= h**f[alias_fof[key]].attrs["h_scaling"]
                    except:
                        if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
                            array = array
                        else:
                            array *= a**int(a_scaling[key])
                            array *= h**int(h_scaling[key])
                    data[i][key] = np.append(data[i][key], array)
                del array
            except:
                pass
        f.close()
    try:
        fname = "{}.hdf5".format(snapfile[i][1])
        f = h5py.File(fname, "r")
    except:
        fname = "{}.0.hdf5".format(snapfile[i][1])
        f = h5py.File(fname, "r")
    try:
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    except:
        try:
            nfile = f["Header"].attrs["NumFiles"]
        except:
            nfile = 1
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
            try:
                array = np.array(f[alias_fof[key]])
            except:
                continue
            try:
                array *= a**f[alias_fof[key]].attrs["a_scaling"]
                array *= h**f[alias_fof[key]].attrs["h_scaling"]
            except:
                if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
                    print(a_scaling[key], h_scaling[key], key)
                    array = array
                else:
                    print(a_scaling[key], h_scaling[key], key)
                    array *= a**int(a_scaling[key])
                    array *= h**int(h_scaling[key])
            if len(np.shape(array)) == 1:
                print(a_scaling[key], h_scaling[key], key)
                # scalar value
                data[i][key] = np.append(data[i][key], array)
            else:
                print(data[i][key].shape[1])
                print(array.shape[1])
                if data[i][key].shape[1] != array.shape[1]:
                    if data[i][key].shape[1] < array.shape[1]:
                        data[i][key] = np.hstack((data[i][key], np.zeros((data[i][key].shape[0], array.shape[1] - data[i][key].shape[1]))))
                    else:
                        array = np.hstack((array, np.zeros((array.shape[0], data[i][key].shape[1] - array.shape[1]))))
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
   
#computing radial profiles
# log radius

# computing radial profiles
# log radius
for i in range(len(snapfile)):
    r2 \
        = (data[i]["sphpos"].T[0] - data[i]["halopos"][0][0])**2 \
        + (data[i]["sphpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["sphpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["sphlogr"] = np.log10(np.sqrt(r2))
    data[i]["sphX"] = data[i]["sphpos"].T[0] 
    data[i]["sphY"] = data[i]["sphpos"].T[1] 
    data[i]["sphZ"] = data[i]["sphpos"].T[2] 
    r2 \
        = (data[i]["dmpos"].T[0] - data[i]["halopos"][0][1])**2 \
        + (data[i]["dmpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["dmpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["dmlogr"] = np.log10(np.sqrt(r2))
    data[i]["dmX"] = data[i]["dmpos"].T[0] 
    data[i]["dmY"] = data[i]["dmpos"].T[1] 
    data[i]["dmZ"] = data[i]["dmpos"].T[2] 
    r2 \
        = (data[i]["starpos"].T[0] )**2 \
        + (data[i]["starpos"].T[1] )**2\
        + (data[i]["starpos"].T[2] )**2
    data[i]["starlogr"] = np.log10(np.sqrt(r2))
    data[i]["starX"] = data[i]["starpos"].T[0] 
    data[i]["starY"] = data[i]["starpos"].T[1] 
    data[i]["starZ"] = data[i]["starpos"].T[2] 



# initialize profile dictionary
profile = [{} for i in range(len(snapfile))]

#################Halo_mass############
from colossus.cosmology import cosmology
from colossus.lss import mass_function
HaloMass = []
HaloRV = []
HaloMV = []
HaloMass0 = []
HaloRV0 = []
mfunc_tinker08 = []
mfunc_press74 = []
for i in range(len(snapfile)):
    HaloMass.append(data[i]['halomass'])
    HaloMV.append(data[i]['haloMV'])
    HaloRV.append(data[i]['haloRV'])
    print("Halomass0 = ", HaloMass[i][0])
    print("HaloMV = ", HaloMV[i][0])
    print("HaloRV = ", HaloRV[i][0])
    sys.stdout.flush()
    HaloMass0.append(HaloMass[i][0]*1e10)
    HaloRV0.append(HaloRV[i][0])
    sys.stdout.flush()
    cosmology.setCosmology('WMAP9')
    mfunc_tinker08.append(mass_function.massFunction(HaloMass[i], 0.0, mdef = 'vir', model = 'tinker08'))
    mfunc_press74.append(mass_function.massFunction(HaloMass[i], 0.0, mdef = 'fof', model = 'press74'))

    

# density profile
for i in range(len(snapfile)):
    #gas mass in shell
    mshell = np.histogram(data[i]["sphlogr"], bins=Xbins,
                          weights=1e10 * data[i]["sphmass"])[0]
    # volume of shell
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["sphrho"] = mshell / vshell
    #dm mass in shell
    mshell = np.histogram(data[i]["dmlogr"], bins=Xbins,
                          weights=1e10 * data[i]["dmmass"])[0]
    # volume of shell
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["dmrho"] = mshell / vshell
    #star mass in shell
    mshell = np.histogram(data[i]["starlogr"], bins=Xbins,
                          weights=1e10 * data[i]["starmass"])[0]
    # volume of shell
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["starrho"] = mshell / vshell
# temperature profile
# conversion factor from u[km^2/s^2] to T[K]
# T[K] = (gamma - 1) * mu * mp / kB * 1e10 * u[km^2/s^2]
u2t = 2/3*0.588*1.67e-24/1.38e-16 * 1e10
#for i in range(len(snapfile)):
    #NT = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=data[i]["u"] * u2t)[0]
    #N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    #profile[i]["temperature"] = NT / N

for i in range(len(snapfile)):
    NT = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=data[i]["T"])[0]
    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    profile[i]["temperature"] = NT / N
# pressure profile
# P[Msun km^2/s^2 / Mpc^3] = (gamma - 1) * 1e10 * rho[10^10 Msun/Mpc^3] * u[km^2/s^2]
for i in range(len(snapfile)):
    NP = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=2/3 * 1e10 * data[i]["rho"] * data[i]["u"])[0]
    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    profile[i]["pressure"] = NP / N
# entropy profile
# S = (gamma - 1) * rho^(1 - gamma) * u
for i in range(len(snapfile)):
    NS = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=2/3 * data[i]["rho"]**(-2/3) * data[i]["u"])[0]
    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    profile[i]["entropy"] = NS / N
#ionization fraction profile
#ionization fraction profile
Snap_num = len(snapfile)
for i in range(len(snapfile)):
    SPHmass_o = data[i]["sphmass"]
    SPHmass_cgs = SPHmass_o*SPHmasstocgs
    F_e = data[i]["n_HI"] + data[i]["n_HeI"]*0.5
    F_HI = data[i]["n_HI"]
    #F_HII = data[i]["n_HII"]
    #F_DI = data[i]["n_DI"]
    #F_DII = data[i]["n_DII"]
    #F_H2I = data[i]["n_H2I"]
    #F_H2II = data[i]["n_H2II"]
    F_HeI = data[i]["n_HeI"]
    #F_HeII = data[i]["n_HeII"]
    #F_HeIII = data[i]["n_HeIII"]
    N_e = SPHmass_cgs*F_e/mH
    N_HI = SPHmass_cgs*F_HI/mH
    #N_HII = SPHmass_cgs*F_HII/mH
    #N_DI = SPHmass_cgs*F_DI/mH
    #N_DII = SPHmass_cgs*F_DII/mH
    #N_H2I = SPHmass_cgs*F_H2I/mH
    #N_H2II = SPHmass_cgs*F_H2II/mH
    N_HeI = SPHmass_cgs*F_HeI/(4*mH)
    #N_HeII = SPHmass_cgs*F_HeII/(4*mH)
    #N_HeIII = SPHmass_cgs*F_HeIII/(4*mH)
    #NHII = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights= N_HII)[0]
    NHI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HI)[0]
    Ne = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_e)[0]
   # NDI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=N_DI)[0]
    #NDII = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=N_DII)[0]
    NHeI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HeI)[0]
    #NHeII = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_HeII )[0]
    #NHeIII = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_HeIII)[0] 
    #NH2I = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=N_H2I)[0]  
    #NH2II = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=N_H2II)[0]                  
   # profile[i]["ionization_H_atom"] = NHI / (NHI+NHII)
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["Ionization"] = Ne/((3.085*10**-24)**-3)/vshell
    #profile[i]['NI_e'] = NHII + NHeII + 2*NHeIII
    Mu_e = 1.167
    Mu_H = 1.3
    profile[i]["mNFW_ne"] = Modified_NFW(np.power(10, Xpoints), HaloRV[i][0], 1e10*HaloMV[i][0],2 ,2)/mH*Mu_e/Mu_H*MsunTog/(MpcTocm)**3
    profile[i]["NFW_ne"] = NFW(np.power(10, Xpoints), HaloRV[i][0], 1e10*HaloMV[i][0])/mH*Mu_e/Mu_H*MsunTog/(MpcTocm)**3
    profile[i]["sphne"] = Mu_e * profile[i]["sphrho"] / (mH * Mu_H)*MsunTog/(MpcTocm)**3
    profile[i]["dmne"] = Mu_e * profile[i]["dmrho"] / (mH * Mu_H)*MsunTog/(MpcTocm)**3
    profile[i]["starne"] = Mu_e * profile[i]["starrho"] / (mH * Mu_H)*MsunTog/(MpcTocm)**3

# temperature profile
print("start data storing")
sys.stdout.flush()
# 假设data和Halomass是你的NumPy数组变量
#data = np.array(data)
#Halomass = np.array(Halomass)

# 指定保存的HDF5文件名
result_dir= "results"
Halo_filename = []
Data_filename = []
Box_num = []
for i in range(len(snapfile)):
    split_path = snapfile[i][0].split("Data")
    Box_Len = 100
    Box_num.append(Box_Len)
    file_num = (snapfile[i][0].split("snapshot_")[-1])
    new_path = os.path.join(split_path[0], result_dir)
    # 判断目录是否存在
    if not os.path.exists(new_path):
        # 创建目录
        os.makedirs(new_path)
    Halo_name = "halo_{}_{}.h5".format(Box_Len, file_num)
    data_name = "data_{}_{}.h5".format(Box_Len, file_num)
    Halo_path = os.path.join(new_path, Halo_name)
    Data_path = os.path.join(new_path, data_name)
    Halo_filename.append(Halo_path)
    Data_filename.append(Data_path)

# 尝试创建HDF5文件并将数据写入Halo_file
for i in range(len(snapfile)):
    if os.path.exists(Halo_filename[i]):
        os.remove(Halo_filename[i])
    with h5py.File(Halo_filename[i], "w") as hf:
        hf.create_dataset("Halomass", data=HaloMass[i])
        hf.create_dataset("HaloRV", data=HaloRV[i])
        hf.create_dataset("HaloMV", data=HaloMV[i])
        hf.create_dataset("mfunc_tinker08", data=mfunc_tinker08[i])
        hf.create_dataset("mfunc_press74", data=mfunc_press74[i])

# 尝试创建HDF5文件并将数据写入Data_file
for i in range(len(snapfile)):
    if os.path.exists(Data_filename[i]):
        os.remove(Data_filename[i])
    # 保存data中的所有内容到HDF5文件
    with h5py.File(Data_filename[i], "w") as hf:
        for i, d in enumerate(data):
            group_name = f"data"
            if group_name in hf:
                # 删除已经存在的组
                del hf[group_name]
            group = hf.create_group(group_name)
            for key, value in d.items():
                if isinstance(value, np.ndarray):
                    group.create_dataset(key, data=value)
                else:
                    group[key] = value


print("start plotting")# %%
# plot density profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    exponent = int(math.log10(1e10*HaloMass[i][0]))
    plt.plot(Xpoints, profile[i]["sphrho"], color=cmap(
        i), label="{} Mpc, gas ($M_H$ ={:.2f}$\\times$10$^{{{}}}$ $\mathrm{{M_{{\odot}}}}$)".format(File_Name[i], 1e10*HaloMass[i][0]/ (10 ** exponent), exponent))#"{}, gas".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["dmrho"], linestyle="dashed", color=cmap(
        i), label="{} Mpc, dark matter".format(File_Name[i]))#"{}, dark matter".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["starrho"], linestyle="dotted", color=cmap(
        i), label="{} Mpc, star".format(File_Name[i]))#"{}, dark matter".format(snapfile[i][0]))
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"$\rho$ [M$_\odot$ Mpc$^{-3}$]")
    plt.legend()
    plt.savefig(f"{storage_path}/density_zoom_{File_Name[i]}.png", bbox_inches="tight")
    plt.show()
    plt.close()

del HaloMass, mfunc_tinker08, mfunc_press74
# plot temperature profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["temperature"],
             color=cmap(i), label="{} Mpc, temperature".format(File_Name[i]))#"{}".format(snapfile[i][0]))
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"T [K]")
    plt.legend()
    plt.savefig(f"{storage_path}/temperature_zoom_{File_Name[i]}.png", bbox_inches="tight")
    plt.show()
    plt.close()
# plot pressure profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["pressure"], color=cmap(
        i), label="{} Mpc, pressure".format(File_Name[i]))#"{}".format(snapfile[i][0]))
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"P [M$_\odot$ km$^2$ s$^{-2}$ Mpc$^{-3}$]")
    plt.legend()
    plt.savefig(f"{storage_path}/dpressure_zoom_{File_Name[i]}.png", bbox_inches="tight")
    plt.show()
    plt.close()
# plot entropy profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["entropy"], color=cmap(
        i), label="{} Mpc, entropy".format(File_Name[i]))#"{}".format(snapfile[i][0]))
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"S [(10$^{10}$ M$_\odot$ Mpc$^{-3}$)$^{-2/3}$ km$^2$ s$^{-2}$]")
    plt.legend()
    plt.savefig(f"{storage_path}/dentropy_zoom_{File_Name[i]}.png", bbox_inches="tight")
    plt.show()
    plt.close()


# plot ionization fraction profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["Ionization"], color=cmap(
        i), label="{} Mpc".format(File_Name[i]))
    plt.plot(Xpoints, profile[i]["NFW_ne"], color=cmap(
        i), linestyle = "dashed", label="{} Mpc, NFW".format(File_Name[i]))#"{}, gas".format(snapfile[i][0]))
    #plt.plot(Xpoints, profile[i]["ionization1"], color=cmap(
        #i), label="{}".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["mNFW_ne"], color=cmap(
        i), linestyle = "dotted", label="{} Mpc, mNFW".format(File_Name[i]))
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
    plt.legend()
    plt.savefig(f"{storage_path}/Ionization_zoom{File_Name[i]}.png", bbox_inches="tight")
    plt.show()
    plt.close()

plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")

for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["sphne"], color=cmap(i), label="{} Mpc, Gas".format(File_Name[i]))
    plt.plot(Xpoints, profile[i]["dmne"], color=cmap(i), linestyle="dashdot", label="{} Mpc, DM".format(File_Name[i])) # 如果你还想绘制暗物质的密度（通常是0或非常接近0）
    # plt.plot(Xpoints, profile[i]["starne"], color=cmap(i), linestyle="dotted", label="{} Mpc, Star".format(Box_num[i])) # 如果你还想绘制恒星的密度（通常是0或非常接近0）
    plt.plot(Xpoints, profile[i]["NFW_ne"], color=cmap(
        i), linestyle = "dashed", label="{} Mpc, NFW".format(File_Name[i]))#"{}, gas".format(snapfile[i][0]))
    #plt.plot(Xpoints, profile[i]["ionization1"], color=cmap(
        #i), label="{}".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["mNFW_ne"], color=cmap(
        i), linestyle = "dotted", label="{} Mpc, mNFW".format(File_Name[i]))
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
    plt.legend()
    plt.savefig(f"{storage_path}/Electron_Density_zoom_{File_Name[i]}.png", bbox_inches="tight")
    plt.show()
    plt.close()


halo_coords = {} # Initialize a new dictionary to store halo coordinates
for i in range(len(snapfile)):
    halo_coords[i] = {} # Create a sub-dictionary for each snapshot
    for j in range(4):
        
        # Calculate SPH, DM, and Star coordinates relative to the halo
        r2_sph = (data[i]["sphpos"].T[0] - data[i]["halopos"][j][0])**2 + \
                 (data[i]["sphpos"].T[1] - data[i]["halopos"][j][1])**2 + \
                 (data[i]["sphpos"].T[2] - data[i]["halopos"][j][2])**2
                 
        r2_dm = (data[i]["dmpos"].T[0] - data[i]["halopos"][j][0])**2 + \
                (data[i]["dmpos"].T[1] - data[i]["halopos"][j][1])**2 + \
                (data[i]["dmpos"].T[2] - data[i]["halopos"][j][2])**2
                
        r2_star = (data[i]["starpos"].T[0] - data[i]["halopos"][j][0])**2 + \
                  (data[i]["starpos"].T[1] - data[i]["halopos"][j][1])**2 + \
                  (data[i]["starpos"].T[2] - data[i]["halopos"][j][2])**2
        
        # Store the halo-specific coordinates in the dictionary
        halo_coords[i][j] = {
            "sphlogr": np.log10(np.sqrt(r2_sph)).astype(np.float32),
            "dmlogr": np.log10(np.sqrt(r2_dm)).astype(np.float32),
            "starlogr": np.log10(np.sqrt(r2_star)).astype(np.float32)
        }
        del r2_sph 
        del r2_dm 
        del r2_star
# density profile
print("Plotting N-R")


# initialize profile dictionary
profile = [{} for i in range(len(snapfile))]
# density profile
for i in range(len(snapfile)):
    # mass in shell
    mshell = np.histogram(data[i]["sphlogr"], bins=Xbins,
                          weights=1e10 * data[i]["sphmass"])[0]
    # volume of shell
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["sphrho"] = mshell / vshell
    # mass in shell
    mshell = np.histogram(data[i]["dmlogr"], bins=Xbins,
                          weights=1e10 * data[i]["dmmass"])[0]
    # volume of shell
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["dmrho"] = mshell / vshell
# temperature profile
# conversion factor from u[km^2/s^2] to T[K]
# T[K] = (gamma - 1) * mu * mp / kB * 1e10 * u[km^2/s^2]
u2t = 2/3*0.588*1.67e-24/1.38e-16 * 1e10
#for i in range(len(snapfile)):
    #NT = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=data[i]["u"] * u2t)[0]
    #N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    #profile[i]["temperature"] = NT / N

for i in range(len(snapfile)):
    NT = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=data[i]["T"])[0]
    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    profile[i]["temperature"] = NT / N
# pressure profile
# P[Msun km^2/s^2 / Mpc^3] = (gamma - 1) * 1e10 * rho[10^10 Msun/Mpc^3] * u[km^2/s^2]
for i in range(len(snapfile)):
    NP = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=2/3 * 1e10 * data[i]["rho"] * data[i]["u"])[0]
    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    profile[i]["pressure"] = NP / N
# entropy profile
# S = (gamma - 1) * rho^(1 - gamma) * u
for i in range(len(snapfile)):
    NS = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=2/3 * data[i]["rho"]**(-2/3) * data[i]["u"])[0]
    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    profile[i]["entropy"] = NS / N
#ionization fraction profile
for i in range(len(snapfile)):
    NII = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights= data[i]["n_HII"])[0]
    NI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=data[i]["n_HI"])[0]
    profile[i]["ionization"] = NII / (NI+NII)
# %


    # 设置参数
for ii in range(len(snapfile)):
    sphX = data[0]["sphpos"].T[0]
    sphY = data[0]["sphpos"].T[1]
    sphZ = data[0]["sphpos"].T[2]

    starX = data[0]["starpos"].T[0]
    starY = data[0]["starpos"].T[1]
    starZ = data[0]["starpos"].T[2]
    sphX_min = np.min(sphX)
    sphX_max = np.max(sphX)
    sphY_min = np.min(sphY)
    sphY_max = np.max(sphY)
    sphZ_min = np.min(sphZ)
    sphZ_max = np.max(sphZ)
    Bin_num = 200
    sphX_bins = np.linspace(sphX_min, sphX_max, Bin_num)
    sphY_bins = np.linspace(sphY_min, sphY_max, Bin_num)
    sphZ_bins = np.linspace(sphZ_min, sphZ_max, Bin_num)

    starX_min = np.min(starX)
    starX_max = np.max(starX)
    starY_min = np.min(starY)
    starY_max = np.max(starY)
    starZ_min = np.min(starZ )
    starZ_max = np.max(starZ )

    starX_bins = np.linspace(starX_min, starX_max, Bin_num)
    starY_bins = np.linspace(starY_min, starY_max, Bin_num)
    starZ_bins = np.linspace(starZ_min, starZ_max, Bin_num)
    dx = sphX_bins[1] - sphX_bins[0]
    dy = sphY_bins[1] - sphY_bins[0]
    dz = sphZ_bins[1] - sphZ_bins[0]
    diag = np.sqrt(2)/2*dx
    #h_L_max = np.ceil(np.max(data[0]['smoothlen']/diag)) ######向上取整
    #gird_num = h_L_max + 1
    dSxz = dx*dz
    if center_opt:
        halo_center = np.array([data[ii]["halopos"][0][0], data[ii]["halopos"][0][1], data[ii]["halopos"][0][2]])
        if File_Name[ii] == "AGORA":
            f_e = data[ii]["n_HI"] + data[i]["n_HeI"]*0.5
        else:
            f_e = data[ii]["n_e"]
    else:
        if File_Name[ii] == "Dwarf":
            halo_center = np.array([data[ii]["halopos"][0][0]-0.4, data[ii]["halopos"][0][1], data[ii]["halopos"][0][2]+0.4])
            f_e = data[ii]["n_e"]
        elif File_Name[ii] == "AGORA":
            halo_center = np.array([data[ii]["halopos"][0][0]-0.14, data[ii]["halopos"][0][1], data[ii]["halopos"][0][2]+0.14])
            f_e = data[ii]["n_HI"] + data[i]["n_HeI"]*0.5
        elif File_Name[ii] == "GalCluster":
            halo_center = np.array([data[ii]["subhalopos"][1][0], data[ii]["subhalopos"][1][1], data[ii]["subhalopos"][1][2]])
            f_e = data[ii]["n_e"]
        else: 
            print(f"No matched galaxy called {File_Name[ii]}")
    print(f"Galaxy_type, center_type, Halo_center: {File_Name[ii]}, {center_opt}, {halo_center}")
    sys.stdout.flush()
    from matplotlib.colors import LogNorm
    SPHMasses, xedges, zedges = histogram2d(sphX, sphZ, bins = [sphX_bins, sphZ_bins], weights = (data[0]["sphmass"]))
    X, Z = np.meshgrid(xedges, zedges)
    hh = plt.pcolormesh(X, Z, SPHMasses.T*1e10+1, cmap='rainbow', norm=LogNorm())
    plt.scatter(data[0]["subhalopos"][0][0], data[0]["subhalopos"][0][2], marker = '*', color = 'k')
    #plt.scatter(data[1]["halopos"][0][0], data[1]["halopos"][0][2], marker = '*', color = 'r')

    #plt.scatter(data[0]["halopos"][0][0], data[0]["halopos"][0][2], marker = '*', color = 'r')
    #plt.scatter(51.8,49, marker = '*', color = 'green')
    #plt.xlim(20,24)
    #plt.ylim(22,26)
    plt.xlabel(r"X [Mpc]")
    plt.ylabel(r"Y [Mpc]")
    cb = plt.colorbar(hh)
    cb.set_label('SPH Mass [M$\odot$]')  #设置colorbar的标签字体
    plt.savefig(f"{storage_path}/SPHMass-Cordinates_zoom_{File_Name[ii]}.png", bbox_inches="tight", dpi = 500)
    plt.show()  
    plt.close()


    # SPH Mass Column Density
    SPHMasses, xedges, zedges = np.histogram2d(sphX, sphZ, bins=[sphX_bins, sphZ_bins], weights=data[0]["sphmass"])
    X, Z = np.meshgrid(xedges[:-1], zedges[:-1])
    SPH_area = (xedges[1] - xedges[0]) * (zedges[1] - zedges[0])
    SPH_column_density = SPHMasses.T * 1e10 / SPH_area  +1
    plt.pcolormesh(X, Z, SPH_column_density, cmap='rainbow', norm=LogNorm())
    plt.xlabel(r"X [Mpc]", fontdict=font)
    plt.ylabel(r"Z [Mpc]", fontdict=font)
    #plt.xlim(60,100)
    #plt.ylim(60,100)
    cb = plt.colorbar()
    cb.set_label(r'$\Sigma_{SPH}$ [M$_\odot$ / Mpc$^2$]', fontdict=font)
    plt.tight_layout()
    plt.scatter(data[0]["halopos"][0][0], data[0]["halopos"][0][2], marker = '*', color = 'k')
    plt.savefig(f"{storage_path}/SPHrho-Cordinates_zoomin_{File_Name[ii]}.png", bbox_inches="tight", dpi = 500)
    plt.show()
    plt.close()

    # SPH Mass Column Density
    SPHMasses, xedges, zedges = np.histogram2d(sphX, sphZ, bins=[sphX_bins, sphZ_bins], weights=data[0]["sphmass"])
    X, Z = np.meshgrid(xedges[:-1], zedges[:-1])
    SPH_area = (xedges[1] - xedges[0]) * (zedges[1] - zedges[0])
    SPH_column_density = SPHMasses.T * 1e10 / SPH_area  +1
    plt.pcolormesh(X, Z, SPH_column_density, cmap='rainbow', norm=LogNorm())
    plt.xlabel(r"X [Mpc]", fontdict=font)
    plt.ylabel(r"Z [Mpc]", fontdict=font)
    #plt.xlim(60,100)
    #plt.ylim(60,100)
    cb = plt.colorbar()
    cb.set_label(r'$\Sigma_{SPH}$ [M$_\odot$ / Mpc$^2$]', fontdict=font)
    plt.tight_layout()
    plt.scatter(data[0]["halopos"][0][0], data[0]["halopos"][0][2], marker = '*', color = 'k')
    plt.savefig(f"{storage_path}/SPHrho-Cordinates_zoomin_{File_Name[ii]}.png", bbox_inches="tight", dpi = 500)
    plt.show()
    plt.close()

    StarMasses, xedges, zedges = histogram2d(starX, starZ, bins = [starX_bins, starZ_bins], weights = (data[ii]["starmass"]))

    X, Z = np.meshgrid(xedges, zedges)
    plt.pcolormesh(X, Z, StarMasses.T, cmap='rainbow')
    plt.xlabel(r"X [Mpc]")
    plt.ylabel(r"Y [Mpc]")
    hh = plt.pcolormesh(X, Z, StarMasses, cmap='rainbow', norm=LogNorm())
    cb = plt.colorbar(hh)
    cb.set_label('Star Mass [M$\odot$]')#设置colorbar的标签字体
    plt.tight_layout()
    #plt.scatter(data[0]["halopos"][0][0], data[0]["halopos"][0][2], marker = '*', color = 'k')
    plt.savefig(f"{storage_path}/StarMass-Cordinates_zoom_{File_Name[ii]}.png", bbox_inches="tight", dpi = 500)
    plt.show()  
    plt.close()



    LINE = 100 # 视线数量
    dtheta = np.pi / LINE
    dpsi = 2 * np.pi / LINE
    los_vecs = np.zeros((LINE**2, 3))
    for n in range(LINE):
        for m in range(LINE):
            theta = (0.5 + n) * dtheta
            psi = (0.5 + m) * dpsi
            los_vecs[n*LINE+m, 0] = np.sin(theta) * np.cos(psi)
            los_vecs[n*LINE+m, 1] = np.sin(theta) * np.sin(psi)
            los_vecs[n*LINE+m, 2] = np.cos(theta)
    #Boxsize = f["Header"].attrs["BoxSize"]
    #print("Total number of particles: {}".format(NumPart_Total))
    #nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    #SPHdensitytocgs = f['PartType0']['Density'].attrs['to_cgs']
    #SPHmasstocgs = f['PartType0']['Masses'].attrs['to_cgs']


    sphpos = data[ii]['sphpos']
    #SPHmass_o = data[ii]["sphmass"]
    SPHrho = data[ii]['rho']*SPHdensitytocgs
    starpos = data[ii]['starpos']
    starmass_g = data[ii]['starmass']*SPHmasstocgs
    dmpos = data[ii]['dmpos']
    dmmass_g = data[ii]['starmass']*SPHmasstocgs
    f_nHI = data[ii]['n_HI']
    f_nHII = data[ii]['n_HII']
    f_nHeI = data[ii]['n_HeI']
    f_nHeII = data[ii]['n_HeII']
    f_nHeIII = data[ii]['n_HeIII']


    Lbox = Boxsize[ii]/h*a
    #halo_center = np.array([data[ii]["halopos"][0][0], data[ii]["halopos"][0][1], data[ii]["halopos"][0][2]])
    nlos = LINE**2
    LC_num = int(nlos)
    mp = m_p.to(u.g).value
    bin_edges = np.linspace(0, los_length, n_bins+1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_volumes = 4.0/3*np.pi*((bin_edges[1:]*MpcTocm)**3 - (bin_edges[:-1]*MpcTocm)**3)/nlos
    idx_sph, dis_sph = find_particles_within_RV_sph(sphpos, halo_center, Rd, Lbox)
    #idx_star, dis_star = find_particles_within_RV(starpos, halo_center, Rd, Lbox)
    #idx_dm, dis_dm = find_particles_within_RV(dmpos, halo_center, Rd, Lbox)
    new_sphpos = sphpos.copy()
    bin_edges = np.linspace(0, los_length, n_bins+1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    d_bin = bin_edges[1:] - bin_edges[:-1] 

    for i in range(len(idx_sph)):
        if idx_sph[i]<=len(sphpos):
            new_sphpos[idx_sph[i]] = sphpos[idx_sph[i]]
        if idx_sph[i]>len(sphpos):
            new_sphpos[idx_sph[i]-len(sphpos)] = np.mod(sphpos[idx_sph[i] -len(sphpos)] - halo_center + Lbox/2, Lbox) - Lbox/2 + halo_center
            idx_sph[i] = idx_sph[i] - len(sphpos)

    # 计算每个LOS相对于X轴的旋转角度
    los_tree = cKDTree(los_vecs)
    los_centers = np.mean(los_vecs, axis=0)
    #n_bins =100
    ###############以Halo中心为原点的坐标系，得到Rd内的所有粒子的坐标位置###################
    Halo_c_pos = new_sphpos[idx_sph] - halo_center
    Smoothlen = data[ii]['smoothlen']

    Smoothlen_halo_c = Smoothlen[idx_sph]
    Num_Par_withinRd = len(Halo_c_pos)
    sphmass_g = SPHmass_o*SPHmasstocgs
    sphmass_halo_within = sphmass_g[idx_sph]
    f_e_within = f_e[idx_sph]
    SPHrho = data[ii]["rho"]*SPHdensitytocgs
    SPHrho_within = SPHrho[idx_sph]

    gas_density = np.zeros((nlos, n_bins), dtype = "float64")
    n_e_arr1 = np.zeros((nlos, n_bins), dtype = "float64")
    #star_density = np.zeros((nlos, n_bins), dtype = "float64")
    #dm_density = np.zeros((nlos, n_bins), dtype = "float64")
    #bin_edges = np.linspace(0, 0.1, n_bins+1)
    DM_arr = np.zeros((nlos, n_bins))
    #bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    #thetas = np.degrees(np.arctan2(los_centers[:, 1], los_centers[:, 0]))
    start_time = time.time()  # 记录程序开始时间


    # 并行处理
    num_cores = 16 # 核心数设置为8
    start_time = time.time()

    results = Parallel(n_jobs=num_cores)(
        delayed(process_particle)(
            i, Halo_c_pos[i], Smoothlen_halo_c[i], los_vecs, bin_centers, bin_edges, bin_volumes,
            sphmass_halo_within, f_e_within, MpcTocm, mp
        ) for i in tqdm(range(Num_Par_withinRd), desc="Processing particles")
    )

    # 合并结果
    for particle_results in results:
        for x, bin_idx, gas_density_contribution, n_e1_contribution in particle_results:
            gas_density[x][bin_idx] += gas_density_contribution 
            n_e_arr1[x][bin_idx] += n_e1_contribution

    del results
    gc.collect()  # 强制垃圾回收
    end_time = time.time()  # 记录程序结束时间
    run_time = end_time - start_time  # 计算程序运行时间，单位为秒
    print(f"程序已运行时间为：{run_time:.2f}秒")

 
    fig, ax = plt.subplots(figsize=(10, 6))
    n_e_arr_1 = n_e_arr1.copy()
    for i in range(LINE**2):
        ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  n_e_arr_1[i], alpha=0.5)
    #ax.plot(bin_edges[:-1] + d_bin/2,  np.sum(n_e_arr, axis = 0)/len(n_e_arr), alpha=0.5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    #ax.set_xlim(0.01,1)
    #ax.set_ylim(1e-8,1e1)
    ax.set_xlabel('Distance along LOS (kpc/h)')
    ax.set_ylabel('Electron Density (cm$^{-3}$)')
    plt.savefig(f'{storage_path}/ne_arr_zoom_{File_Name[ii]}{opt}_{LC_num}.png', dpi = 400)
    plt.show()
    plt.close() 

    fig, ax = plt.subplots(figsize=(10, 6))
    n_e_arr1_tot = np.zeros(n_bins)
    n_e_arr1_mid = np.zeros(n_bins)
    n_e_arr1_log_tot = np.zeros(n_bins)
    for i in range(n_bins):
        n_e_arr1_mid[i] =  np.median(n_e_arr_1[:,i])
    for i in range(LINE**2):
        n_e_arr1_tot +=  n_e_arr1[i][:]
    for i in range(LINE**2):
        n_e_arr1_log_tot +=  np.log10(n_e_arr_1[i][:])
    lower_bound, upper_band = calculate_error_bands(n_e_arr_1)
    n_e_arr1_mid = median_without_zeros(n_e_arr_1)
    n_e_arr1_lin_mean = linear_mean_without_zeros(n_e_arr_1)
    n_e_arr1_log_mean = log_mean_without_zeros(n_e_arr_1)
    #ax.plot(bin_edges[:-1] + d_bin/2,  np.sum(n_e_arr, axis = 0)/len(n_e_arr), alpha=0.5)
    #ax.set_xscale('log')
    for i in range(LINE**2):
        ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, n_e_arr_1[i], alpha=0.1, c = 'gray')
    #ax.plot(bin_edges[:-1] + d_bin/2, n_e_arr1_tot/LINE**2, alpha=1, label ="linear mean")
    #ax.plot(bin_edges[:-1] + d_bin/2, n_e_arr1_mid, alpha=1, label ="median")
    #ax.plot(bin_edges[:-1] + d_bin/2, 10**(n_e_arr1_log_tot/LINE**2), alpha=1, label ="log mean")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, n_e_arr1_lin_mean, alpha=1, label ="linear mean")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, n_e_arr1_mid, alpha=1, label ="median")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, n_e_arr1_log_mean, alpha=1, label ="log mean")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, lower_bound, label ="1-$\sigma$ Std", c = "r", linestyle = '--')
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, upper_band, alpha=1, c = "r", linestyle = '--')
    ax.set_yscale('log')
    ax.set_xscale('log')
    #ax.set_xlim(0.005,1)
    #ax.set_ylim(10**-6.4,10**-2)
    ax.legend()
    #ax.set_ylim(1e-8,1e1)
    ax.set_xlabel('Distance along LOS (kpc/h)')
    ax.set_ylabel('Electron Density (cm$^{-3}$)')
    plt.savefig(f'{storage_path}/ne_mean_zoom_{File_Name[ii]}{opt}_{LC_num}.png', dpi = 400)
    plt.show()
    plt.close() 

    DM_arr = np.zeros((nlos, n_bins))
    dl = (bin_edges[1:] - bin_edges[:-1])*10**6
    fig, ax = plt.subplots(figsize=(10, 6))
    for i in range(LINE**2):
        for j in range(len(bin_edges)-2):
            #if j == 0:
            DM_arr[i][0] = n_e_arr1[i][0]*dl[0]
            #else:
            DM_arr[i][j+1] = DM_arr[i][j] + n_e_arr1[i][j]*dl[j]
    DM_log_mean = log_mean_without_zeros(DM_arr)
    DM_lin_mean = linear_mean_without_zeros(DM_arr)
    DM_lower_bound, DM_upper_band = calculate_error_bands(DM_arr)
    for i in range(LINE**2):
        ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  DM_arr[i], alpha=0.1, c = 'gray')
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  DM_log_mean, alpha=1, label = 'log mean')
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  DM_lin_mean, alpha=1, label = 'linear mean')
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  DM_lower_bound, alpha=1, label = "1-$\sigma$ Std", c = "r", linestyle = '--')
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  DM_upper_band, alpha=1, c = 'r', linestyle = '--')
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.set_xlabel('Distance along LOS (kpc/h)')
    plt.legend()
    plt.ylabel("DM [pc cm$^{-3}$]")
    plt.savefig(f'{storage_path}/DM_halo_zoom_{File_Name[ii]}{opt}_{LC_num}.png', dpi = 400)
    plt.show()
    plt.close() 


    # 假设 DM_IGM_N 已经被定义并且填充了数据
    # 提取每一行的最后一个元素
    max_DM_values = DM_arr[:, -1]
    # 绘制直方图
    plt.figure(figsize=(10, 6))
    plt.hist(max_DM_values, bins=50, color='blue', alpha=0.7)  # 可以调整bins的数量来更改bin的精细度
    plt.xlabel('Max DM [pc cm$^{-3}$]', fontsize=15)
    plt.ylabel('Frequency', fontsize=15)
    plt.title('Distribution of Maximum DM Values (500 Mpc)', fontsize=18)
    plt.grid(True)  # 添加网格线可以使图表更清晰
    plt.savefig(f'{storage_path}/N_distri_G_{File_Name[ii]}{opt}_{LC_num}.png')
            # 将 n_e_arr1 和 DM_arr 保存为 HDF5 文件



    # 提取每一行的最后一个元素
    max_DM_values = DM_arr[:, -1]

    # 对数变换
    log_max_DM_values = np.log(max_DM_values)

    # 拟合对数正态分布
    shape, loc, scale = lognorm.fit(max_DM_values, floc=0)  # 通过固定loc=0来拟合

    # 计算标准误差
    params = lognorm.fit(max_DM_values, floc=0)
    shape_err = np.std(max_DM_values) / np.sqrt(len(max_DM_values))
    scale_err = np.std(np.log(max_DM_values)) / np.sqrt(len(np.log(max_DM_values)))

    print(f"Shape parameter: {shape} ± {shape_err}")
    print(f"Scale parameter: {scale} ± {scale_err}")

    # 创建对数正态分布的x值范围
    x = np.linspace(min(max_DM_values), max(max_DM_values), 1000)

    # 计算拟合的对数正态分布的概率密度函数
    pdf = lognorm.pdf(x, shape, loc, scale)

    # 绘制直方图和拟合曲线
    plt.figure(figsize=(10, 6))
    plt.hist(max_DM_values, bins=50, density=True, color='blue', alpha=0.7, label='Data')  # 绘制直方图
    plt.plot(x, pdf, 'r-', lw=2, label='Log-Normal fit')  # 绘制拟合曲线
    plt.xlabel('Max DM [pc cm$^{-3}$]', fontsize=15)
    plt.ylabel('Density', fontsize=15)
    plt.title('Distribution of Maximum DM Values (500 Mpc) with Log-Normal Fit', fontsize=18)
    plt.legend()
    plt.grid(True)  # 添加网格线可以使图表更清晰
    plt.savefig(f'{storage_path}/N_distri_{File_Name[ii]}{opt}_{LC_num}.png', dpi=400)
    plt.show()
    plt.close() 

    fig, ax = plt.subplots(figsize=(10, 6))
    gas_density = gas_density.copy()
    for i in range(LINE**2):
        ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc,  gas_density[i], alpha=0.5)
    #ax.plot(bin_edges[:-1] + d_bin/2,  np.sum(n_e_arr, axis = 0)/len(n_e_arr), alpha=0.5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    #ax.set_xlim(0.01,1)
    #ax.set_ylim(1e-8,1e1)
    ax.set_xlabel('Distance along LOS (kpc/h)')
    ax.set_ylabel('Electron Density (g cm$^{-3}$)')
    plt.savefig(f'{storage_path}/ne_arr_zoom_{File_Name[ii]}{opt}_{LC_num}.png', dpi = 400)
    plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    gas_density_tot = np.zeros(n_bins)
    gas_density_mid = np.zeros(n_bins)
    gas_density_log_tot = np.zeros(n_bins)
    for i in range(n_bins):
        gas_density_mid[i] =  np.median(gas_density[:,i])
    for i in range(LINE**2):
        gas_density_tot +=  gas_density[i][:]
    for i in range(LINE**2):
        gas_density_log_tot +=  np.log10(gas_density[i][:])
    gas_lower_bound, gas_upper_band = calculate_error_bands(gas_density)
    gas_density_mid = median_without_zeros(gas_density)
    gas_density_lin_mean = linear_mean_without_zeros(gas_density)
    gas_density_log_mean = log_mean_without_zeros(gas_density)
    #ax.plot(bin_edges[:-1] + d_bin/2,  np.sum(n_e_arr, axis = 0)/len(n_e_arr), alpha=0.5)
    #ax.set_xscale('log')
    for i in range(LINE**2):
        ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, gas_density[i], alpha=0.1, c = 'gray')
    #ax.plot(bin_edges[:-1] + d_bin/2, n_e_arr1_tot/LINE**2, alpha=1, label ="linear mean")
    #ax.plot(bin_edges[:-1] + d_bin/2, n_e_arr1_mid, alpha=1, label ="median")
    #ax.plot(bin_edges[:-1] + d_bin/2, 10**(n_e_arr1_log_tot/LINE**2), alpha=1, label ="log mean")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, gas_density_lin_mean, alpha=1, label ="linear mean")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, gas_density_mid, alpha=1, label ="median")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, gas_density_log_mean, alpha=1, label ="log mean")
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, gas_lower_bound, label ="1-$\sigma$ Std", c = "r", linestyle = '--')
    ax.plot((bin_edges[:-1] + d_bin/2)*Mpctokpc, gas_upper_band, alpha=1, c = "r", linestyle = '--')
    ax.set_yscale('log')
    ax.set_xscale('log')
    #ax.set_xlim(0.005,1)
    #ax.set_ylim(10**-6.4,10**-2)
    ax.legend()
    #ax.set_ylim(1e-8,1e1)
    ax.set_xlabel('Distance along LOS (kpc/h)')
    ax.set_ylabel('Gas Density (cm$^{-3}$)')
    plt.savefig(f'{storage_path}/gas_density_mean_zoom_{File_Name[ii]}{opt}_{LC_num}.png', dpi = 400)
    plt.show()
    plt.close() 
    with h5py.File(f'{storage_path}/zoomin_{File_Name[ii]}_DM_results{opt}_{LC_num}.h5', 'w') as f:
        f.create_dataset('n_e_arr1', data=n_e_arr1)
        f.create_dataset('gas_density', data=gas_density)
        f.create_dataset('DM_arr', data=DM_arr)
        f.create_dataset('pdf', data=pdf)
        f.create_dataset('x_value', data=x)
print(f"store the zoom-in data to zoomin_{File_Name[ii]}_DM_results{opt}_{LC_num}.h5")
print("Task finished!")       