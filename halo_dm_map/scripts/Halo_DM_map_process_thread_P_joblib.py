from cProfile import label
import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import joblib
from joblib import Parallel, delayed
import multiprocessing
from scipy.integrate import quad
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
from astropy.cosmology import Planck15 as cosmo
from scipy.optimize import root_scalar
H0 = cosmo.H0
from astropy.constants import G, c, m_e, m_p
import concurrent
from numba import njit
#from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor  
from mpi4py import MPI
font_label = {
    'family': 'serif',
    'size': 20
}

tick_size = 18 

font_legend= {
    'family': 'serif',
    'size': 16
}
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
#print(H_mass_frac, He_mass_frac)
#f_IGM =  0.65
SPHmasstocgs =  1.989e+43
Mpctokpc = 1e3
warnings.simplefilter('always', RuntimeWarning)
me = 9.1*10**-28
mH = 1.67*10**-24
mp = 1.67*10**-24
solartog = 2.0*10**33
# 宇宙学参数
Omega_m = 0.31  # 物质密度参数
Omega_Lambda = 0.69  # 暗能量密度参数
H_0 = 67.66  # 哈勃常数，单位为 km/s/Mpc
c = 299792.458  # 光速，单位为 km/s
MpcTocm = 3.08567758*10**24
directory_path = "/sqfs/work/hp240141/z6b340/results/CROCODILE_v1/"
storage_path_100f = "/sqfs/work/hp240141/z6b340/results/CROCODILE_v1/DM_map_100f_specific/"
#save_path_100f = './DM_map_100f_figure_joblib_max'
save_path_100f = './DM_map_100f_figure_joblib_specific'
storage_path_100n = "/sqfs/work/hp240141/z6b340/results/CROCODILE_v1/DM_map_100n_specific/"
#save_path_100n = './DM_map_100n_figure_joblib_max'
save_path_100n = './DM_map_100n_figure_joblib_specific'
# 检查目录是否存在，如果不存在则创建目录
h = 0.67742
if not os.path.exists(storage_path_100f):
    os.makedirs(storage_path_100f)
    print(f"Directory {storage_path_100f} created.")
else:
    print(f"Directory {storage_path_100f} already exists.")

if not os.path.exists(save_path_100f):
    os.makedirs(save_path_100f )
    print(f"Directory {save_path_100f} created.")
else:
    print(f"Directory {save_path_100f} already exists.")


if not os.path.exists(storage_path_100n):
    os.makedirs(storage_path_100n)
    print(f"Directory {storage_path_100n} created.")
else:
    print(f"Directory {storage_path_100n} already exists.")

if not os.path.exists(save_path_100n):
    os.makedirs(save_path_100n)
    print(f"Directory {save_path_100n} created.")
else:
    print(f"Directory {save_path_100n} already exists.")


def format_mass_range(mass_range_key):
    # 分割mass_range_key到两部分
    parts = mass_range_key.split('-')
    
    # 将每部分转换为科学计数法并取对数，然后构造LaTeX格式的字符串
    formatted_parts = [r'10^{' + f"{round(math.log10(float(part)),1)}" + '}' for part in parts]
    
    # 将转换后的部分再次组合
    return '-'.join(formatted_parts)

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
# 假设共动距离为5330 Mpc
#@njit
def M6(r, r0, h, D):
    ##unit in cm
    d = np.sqrt((r-r0)**2)
    q = d/h
    V = [2.0, 2*np.pi*d, 4*np.pi*d**2]
    sigma = np.array([1.0/120*3, 7.0/(478.0*np.pi)*3**2, 1.0/(120*np.pi)*3**3])
    if q >= 0 and q < 1.0/3:
        w = (3.0)**5*(1.0 - q)**5 - 6*(3.0)**5*(2.0/3-q)**5 + 15*(3)**5*(1.0/3-q)**5
    elif q >= 1.0/3 and q < 2.0/3:
        w = (3.0)**5*(1.0 - q)**5 - 6*(3.0)**5*(2.0/3-q)**5
    elif q >= 2.0/3 and q < 1.0:
        w = (3.0)**5*(1.0 - q)**5
    else:
        w = 0
    W = h**(-D)*sigma[D-1]*w
    return W
# 计算共动距离和尺度因子的函数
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
    percentiles = [0.15, 99.85] # 0.15th and 99.85th percentiles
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



def calc_ne_LOS_shifted(k, i, LOS_shifted, sphpos, h_smooth_max, Lbox, SPHmasstocgs, f_e, mp, Smoothlen):
    ne_LC_shifted_k_i = 0
    idx_LC, dist_LC = find_particles_within_RV_sph(sphpos, LOS_shifted[k][i], h_smooth_max, Lbox)
    for j in range(len(idx_LC)):
        if idx_LC[j] >= len(sphpos):
            idx_LC[j] = idx_LC[j] - len(sphpos)
        if dist_LC[j] >= Smoothlen[idx_LC[j]]:
            continue
        else:
            weight = M6(dist_LC[j], 0, Smoothlen[idx_LC[j]], 3)
            ne_LC_shifted_k_i += SPHmasstocgs[idx_LC[j]] * f_e[idx_LC[j]] / mp * weight
    return ne_LC_shifted_k_i

def get_halo_indices(halo_group):
    halo_indices = []
    for key in halo_group.keys():
        idx = int(key.replace('halo_', ''))
        halo_indices.append(idx)
    return halo_indices

# Function to load halo data
def load_halo_data(directory_path):
    #halo_100_noAGN = h5py.File(directory_path + "all_ne_DM_2RV_N500_B100_18_n_alongx.h5", 'r')
    haloinfo_100_noAGN_max = h5py.File(directory_path + "all_DM_Haloinfo_2RV_N500_B100_20_n_alongx_max.h5", 'r')
    haloinfo_100_noAGN = h5py.File(directory_path + "all_DM_Haloinfo_2RV_N500_B100_20_n_alongx.h5", 'r')

    #halo_100_AGN = h5py.File(directory_path + "all_ne_DM_2RV_N500_B100_18_f_alongx.h5", 'r')
    haloinfo_100_AGN_max = h5py.File(directory_path + "all_DM_Haloinfo_2RV_N500_B100_20_f_alongx_max.h5", 'r')
    haloinfo_100_AGN = h5py.File(directory_path + "all_DM_Haloinfo_2RV_N500_B100_20_f_alongx.h5", 'r')

    #halo_500_noAGN = h5py.File(directory_path + "all_ne_DM_2RV_N500_B500_alongx.h5", 'r')
    haloinfo_500_noAGN = h5py.File(directory_path + "all_DM_Haloinfo_2RV_N500_B500_24_n_alongx.h5", 'r')
    
    #data_100_noAGN = h5py.File(directory_path + "data_100_018_noAGN.h5", 'r')
    #data_100_AGN = h5py.File(directory_path + "data_100_018_fiducial.h5", 'r')
    #data_500_noAGN = h5py.File(directory_path + "data_500_024.h5", 'r')
    #Halocenter_100_noAGN = data_100_noAGN['data']['halopos']
    #Halocenter_100_AGN = data_100_AGN['data']['halopos']
    #Halocenter_500_noAGN = data_500_noAGN['data']['halopos']
    
    return  haloinfo_100_noAGN, haloinfo_100_AGN, haloinfo_500_noAGN, haloinfo_100_AGN_max, haloinfo_100_noAGN_max



# Function to get top N halos by mass PRIVOUS
def get_top_n_halos(haloinfo_data, n=10):
    top_halos = {}
    for box_key, box_halo_info_data in haloinfo_data.items():
        for mass_range_key, mass_range_data in box_halo_info_data.items():
            halo_masses = []
            for Halo_idx in mass_range_data.keys():
                halomass = mass_range_data[Halo_idx]['Halomass'][()]
                halo_mv = mass_range_data[Halo_idx]['Halo_MV'][()]
                halo_rv = mass_range_data[Halo_idx]['Halo_RV'][()]
                halo_center = mass_range_data[Halo_idx]['halo_center'][()]
                idx = int(Halo_idx.replace('halo_', ''))
                halo_center = Halocenter[idx]
                halo_masses.append((Halo_idx, halomass, halo_mv, halo_rv, halo_center))
            # 排序并获取前n个Halo
            halo_masses.sort(key=lambda x: x[1], reverse=True)
            top_halo_keys = halo_masses[:n]
            if mass_range_key not in top_halos:
                top_halos[mass_range_key] = {}
            for key, halomass, halo_mv, halo_rv, halo_center in top_halo_keys:
                top_halos[mass_range_key][key] = {
                    'Halomass': halomass,
                    'Halo_MV': halo_mv,
                    'Halo_RV': halo_rv,
                    'halo_center': halo_center,
                    'sphpos': mass_range_data[key]['sphpos'][()],
                    'sphmass': mass_range_data[key]['sphmass'][()],
                    'smoothlen': mass_range_data[key]['smoothlen'][()],
                    'f_e': mass_range_data[key]['f_e'][()]
                }
    return top_halos

##############取前n个质量的halo
def get_top_n_halos_mass(haloinfo_data, n=10):
    top_halos = {}
    for box_key, box_halo_info_data in haloinfo_data.items():
        for mass_range_key, mass_range_data in box_halo_info_data.items():
            halo_masses = []
            for Halo_idx in mass_range_data.keys():
                halomass = mass_range_data[Halo_idx]['Halomass'][()]
                halo_mv = mass_range_data[Halo_idx]['Halo_MV'][()]
                halo_rv = mass_range_data[Halo_idx]['Halo_RV'][()]
                halo_center = mass_range_data[Halo_idx]['halo_center'][()]
                halo_masses.append((Halo_idx, halomass, halo_mv, halo_rv, halo_center))
            # 排序并获取前n个Halo
            halo_masses.sort(key=lambda x: x[1], reverse=True)
            top_halo_keys = halo_masses[:n]
            if mass_range_key not in top_halos:
                top_halos[mass_range_key] = {}
            for key, halomass, halo_mv, halo_rv, halo_center in top_halo_keys:
                top_halos[mass_range_key][key] = {
                    'Halomass': halomass,
                    'Halo_MV': halo_mv,
                    'Halo_RV': halo_rv,
                    'halo_center': halo_center,
                    'sphpos': mass_range_data[key]['sphpos'][()],
                    'sphmass': mass_range_data[key]['sphmass'][()],
                    'smoothlen': mass_range_data[key]['smoothlen'][()],
                    'f_e': mass_range_data[key]['f_e'][()]
                }
    return top_halos

##############取前n个序号的halo
def get_top_n_halos_index_number(haloinfo_data, n=10):
    top_halos = {}
    for box_key, box_halo_info_data in haloinfo_data.items():
        for mass_range_key, mass_range_data in box_halo_info_data.items():
            halo_masses = []
            for Halo_idx in mass_range_data.keys():
                halomass = mass_range_data[Halo_idx]['Halomass'][()]
                halo_mv = mass_range_data[Halo_idx]['Halo_MV'][()]
                halo_rv = mass_range_data[Halo_idx]['Halo_RV'][()]
                halo_center = mass_range_data[Halo_idx]['halo_center'][()]
                halo_masses.append((Halo_idx, halomass, halo_mv, halo_rv, halo_center))
            # 按序号排序并获取前n个Halo
            halo_masses.sort(key=lambda x: int(x[0].split('_')[1]))
            top_halo_keys = halo_masses[:n]
            if mass_range_key not in top_halos:
                top_halos[mass_range_key] = {}
            for key, halomass, halo_mv, halo_rv, halo_center in top_halo_keys:
                top_halos[mass_range_key][key] = {
                    'Halomass': halomass,
                    'Halo_MV': halo_mv,
                    'Halo_RV': halo_rv,
                    'halo_center': halo_center,
                    'sphpos': mass_range_data[key]['sphpos'][()],
                    'sphmass': mass_range_data[key]['sphmass'][()],
                    'smoothlen': mass_range_data[key]['smoothlen'][()],
                    'f_e': mass_range_data[key]['f_e'][()]
                }
    return top_halos

##############取AGN和noAGN共有的前n个序号的halo
def get_top_n_halos_index_common(haloinfo_agn, haloinfo_noagn, n=10):
    def extract_halo_info(haloinfo):
        halos = {}
        for box_key, box_halo_info_data in haloinfo.items():
            for mass_range_key, mass_range_data in box_halo_info_data.items():
                halo_masses = []
                for Halo_idx in mass_range_data.keys():
                    halomass = mass_range_data[Halo_idx]['Halomass'][()]
                    halo_mv = mass_range_data[Halo_idx]['Halo_MV'][()]
                    halo_rv = mass_range_data[Halo_idx]['Halo_RV'][()]
                    halo_center = mass_range_data[Halo_idx]['halo_center'][()]
                    halo_masses.append((Halo_idx, halomass, halo_mv, halo_rv, halo_center))
                # 按序号排序
                halo_masses.sort(key=lambda x: int(x[0].split('_')[1]))
                if mass_range_key not in halos:
                    halos[mass_range_key] = {}
                for idx, halomass, halo_mv, halo_rv, halo_center in halo_masses:
                    halos[mass_range_key][idx] = {
                        'Halomass': halomass,
                        'Halo_MV': halo_mv,
                        'Halo_RV': halo_rv,
                        'halo_center': halo_center,
                        'sphpos': mass_range_data[idx]['sphpos'][()],
                        'sphmass': mass_range_data[idx]['sphmass'][()],
                        'smoothlen': mass_range_data[idx]['smoothlen'][()],
                        'f_e': mass_range_data[idx]['f_e'][()]
                    }
        return halos

    halos_agn = extract_halo_info(haloinfo_agn)
    halos_noagn = extract_halo_info(haloinfo_noagn)

    common_halos = {}
    for mass_range_key in halos_agn.keys():
        if mass_range_key in halos_noagn:
            common_keys = set(halos_agn[mass_range_key].keys()) & set(halos_noagn[mass_range_key].keys())
            common_keys = list(common_keys)[:n]
            if common_keys:
                common_halos[mass_range_key] = common_keys

    top_halos_agn = {mass_range_key: {key: halos_agn[mass_range_key][key] for key in keys} for mass_range_key, keys in common_halos.items()}
    top_halos_noagn = {mass_range_key: {key: halos_noagn[mass_range_key][key] for key in keys} for mass_range_key, keys in common_halos.items()}

    return top_halos_agn, top_halos_noagn
#top_halos_100_AGN, top_halos_100_noAGN = get_top_n_halos_index_common(haloinfo_100_AGN, haloinfo_100_noAGN)




############寻找最近的Halo index#############
def get_top_n_halos_nearest_common(haloinfo_agn, haloinfo_noagn, n=10):
    def extract_halo_info(haloinfo):
        halos = {}
        for box_key, box_halo_info_data in haloinfo.items():
            for mass_range_key, mass_range_data in box_halo_info_data.items():
                for Halo_idx in mass_range_data.keys():
                    halomass = mass_range_data[Halo_idx]['Halomass'][()]
                    halo_mv = mass_range_data[Halo_idx]['Halo_MV'][()]
                    halo_rv = mass_range_data[Halo_idx]['Halo_RV'][()]
                    halo_center = mass_range_data[Halo_idx]['halo_center'][()]
                    if mass_range_key not in halos:
                        halos[mass_range_key] = {}
                    halos[mass_range_key][Halo_idx] = {
                        'Halomass': halomass,
                        'Halo_MV': halo_mv,
                        'Halo_RV': halo_rv,
                        'halo_center': halo_center,
                        'sphpos': mass_range_data[Halo_idx]['sphpos'][()],
                        'sphmass': mass_range_data[Halo_idx]['sphmass'][()],
                        'smoothlen': mass_range_data[Halo_idx]['smoothlen'][()],
                        'f_e': mass_range_data[Halo_idx]['f_e'][()]
                    }
        return halos

    def find_nearest_pairs(halos_agn, halos_noagn, n):
        nearest_pairs = {}
        for mass_range_key in halos_agn.keys():
            if mass_range_key in halos_noagn:
                agn_centers = [(idx, halos_agn[mass_range_key][idx]['halo_center']) for idx in halos_agn[mass_range_key].keys()]
                noagn_centers = [(idx, halos_noagn[mass_range_key][idx]['halo_center']) for idx in halos_noagn[mass_range_key].keys()]

                # 计算最近的n对
                pairs = []
                for agn_idx, agn_center in agn_centers:
                    distances = [(noagn_idx, np.linalg.norm(agn_center - noagn_center)) for noagn_idx, noagn_center in noagn_centers]
                    distances.sort(key=lambda x: x[1])
                    nearest_noagn_idx, _ = distances[0]
                    pairs.append((agn_idx, nearest_noagn_idx))

                # 选择前n个
                nearest_pairs[mass_range_key] = pairs[:n]
        return nearest_pairs

    halos_agn = extract_halo_info(haloinfo_agn)
    halos_noagn = extract_halo_info(haloinfo_noagn)

    nearest_pairs = find_nearest_pairs(halos_agn, halos_noagn, n)

    top_halos_agn = {mass_range_key: {agn_idx: halos_agn[mass_range_key][agn_idx] for agn_idx, _ in pairs} for mass_range_key, pairs in nearest_pairs.items()}
    top_halos_noagn = {mass_range_key: {noagn_idx: halos_noagn[mass_range_key][noagn_idx] for _, noagn_idx in pairs} for mass_range_key, pairs in nearest_pairs.items()}

    return top_halos_agn, top_halos_noagn


def get_specific_halos_combined(haloinfo_data1, haloinfo_data2, keys_from_1, keys_from_2):
    """
    Extract specific halos from two haloinfo_data sources and combine them into a single dict.

    Args:
        haloinfo_data1 (dict): First halo data source (e.g., 100 Mpc).
        haloinfo_data2 (dict): Second halo data source (e.g., 500 Mpc).
        keys_from_1 (set): Halo keys to extract from haloinfo_data1.
        keys_from_2 (set): Halo keys to extract from haloinfo_data2.

    Returns:
        dict: Combined selected halos with structure {mass_range_key: {halo_key: halo_data}}.
    """
    selected_halos = {}

    def extract_halos(haloinfo_data, target_halo_keys):
        for box_key, box_halo_info_data in haloinfo_data.items():
            for mass_range_key, mass_range_data in box_halo_info_data.items():
                for halo_key in mass_range_data:
                    if halo_key in target_halo_keys:
                        if mass_range_key not in selected_halos:
                            selected_halos[mass_range_key] = {}
                        selected_halos[mass_range_key][halo_key] = {
                            'Halomass': mass_range_data[halo_key]['Halomass'][()],
                            'Halo_MV': mass_range_data[halo_key]['Halo_MV'][()],
                            'Halo_RV': mass_range_data[halo_key]['Halo_RV'][()],
                            'halo_center': mass_range_data[halo_key]['halo_center'][()],
                            'sphpos': mass_range_data[halo_key]['sphpos'][()],
                            'sphmass': mass_range_data[halo_key]['sphmass'][()],
                            'smoothlen': mass_range_data[halo_key]['smoothlen'][()],
                            'f_e': mass_range_data[halo_key]['f_e'][()],
                        }

    # 提取两个 source 的 halo
    extract_halos(haloinfo_data1, keys_from_1)
    extract_halos(haloinfo_data2, keys_from_2)

    return selected_halos


####################jit acceleration
# 定义加速部分的函数，用于处理线积分密度和累加
def accelerated_density_calculation(z_bins, idx_LC, dist_LC, smoothlen, sphmass, f_e, MpcTocm, dz, Omega_0, Omega_Lambda, H_0, z_center, c):
    ne_LC_shifted = np.zeros(len(z_bins))

    for k, z in enumerate(z_bins):
        for m in range(len(idx_LC)):
            if dist_LC[m] >= smoothlen[idx_LC[m]]:
                continue
            else:
                weight = M6(dist_LC[m] * MpcTocm, 0, smoothlen[idx_LC[m]] * MpcTocm, 3)
                ne_LC_shifted[k] += sphmass[idx_LC[m]] * f_e[idx_LC[m]] / 1.67e-24 * weight

    DM = np.zeros(len(z_bins) - 1)
    DM[0] = c / H_0 * ne_LC_shifted[0] * (1 + z_center[0]) * dz[0] / np.sqrt(Omega_0 * (1 + z_center[0]) ** 3 + Omega_Lambda) * 1e6
    for k in range(1, len(z_bins) - 1):
        DM[k] = DM[k - 1] + c / H_0 * ne_LC_shifted[k] * dz[k] / np.sqrt(Omega_0 * (1 + z_center[k]) ** 3 + Omega_Lambda) * 1e6

    return DM

def calculate_column_density(halo, Lbox, grid_size=100, z_grid_size=10, process_id=0, process_n_jobs=5, axis=2):
    HaloRV = halo['Halo_RV']
    halo_center = halo['halo_center']
    sphpos = halo['sphpos']
    sphmass = halo['sphmass'] * SPHmasstocgs
    smoothlen = halo['smoothlen']
    f_e = halo['f_e']
    h_smooth_max = np.max(smoothlen)
    
    column_density_map = np.zeros((grid_size, grid_size))
    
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
            # 调用加速的部分计算
            DM = accelerated_density_calculation(z_bins, idx_LC, dist_LC, smoothlen, sphmass, f_e, MpcTocm, dz, Omega_0, Omega_Lambda, H_0, z_center, c)
        
        return i, j, DM[-1]

    total_iterations = grid_size * grid_size
    start_time = time.time()

    with tqdm(total=total_iterations, desc=f"Rank {rank}-Process {process_id}") as pbar:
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
    print(f"rank {rank}-Process {process_id} - Total execution time: {total_time:.2f} seconds")

    return column_density_map, x_bins, y_bins


###########Orignal column density calculation

def calculate_column_density(halo, Lbox, grid_size=100, z_grid_size=10, process_id=0, process_n_jobs=5, axis=2):
    HaloRV = halo['Halo_RV']
    halo_center = halo['halo_center']
    sphpos = halo['sphpos']
    print(f"len_sphpos: {len(sphpos)}")
    sys.stdout.flush()
    sphmass = halo['sphmass'] * SPHmasstocgs
    smoothlen = halo['smoothlen']
    f_e = halo['f_e']
    h_smooth_max = np.max(smoothlen)
    print(f"h_smooth_max:{h_smooth_max}")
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

    with tqdm(total=total_iterations, desc=f"Rank {rank}-Process {process_id}") as pbar:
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
    print(f"rank {rank}-Process {process_id} - Total execution time: {total_time:.2f} seconds")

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


def save_to_hdf5(file_path, x_bins, y_bins, column_density_map, bin_centers, mean_DM, median_DM, lower_bound, upper_bound, halo):
    with h5py.File(file_path, 'w') as f:
        f.create_dataset('x_bins', data=x_bins)
        f.create_dataset('y_bins', data=y_bins)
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


##############MPI paralell
def process_halo(halo_key, halo, hf, save_path, Lbox=100, AGN_info="n", rank=0, process_n_jobs=5, process_id=0):
    print("==== process_halo 参数 ====")
    print(f"halo_key: {halo_key}")
    print(f"save_path: {save_path}")
    print(f"Lbox: {Lbox}")
    print(f"AGN_info: {AGN_info}")
    print(f"rank: {rank}")
    print(f"process_n_jobs: {process_n_jobs}")
    print(f"process_id: {process_id}")
    h = 0.67742
    halomass = halo['Halomass'] * 1e10
    log_halomass = np.log10(halomass)
    HaloRV = halo['Halo_RV'] * 1e3  # Convert HaloRV to kpc
    column_density_map, x_bins, y_bins = calculate_column_density(halo, Lbox/h, 100, 100, process_id, process_n_jobs)
    halo_index = int(halo_key.replace('halo_', ''))
    log_column_density_map = np.log10(column_density_map + 1e-10)
    # Plot and save column density map
    extent = [x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]]
    plt.imshow(log_column_density_map, cmap='viridis', origin='lower', extent=extent)
    cbar = plt.colorbar()
    cbar.set_label('log$_{10}$ DM [pc cm$^{-3}$]', fontdict=font_label)
    cbar.ax.tick_params(labelsize=13)
    plt.title(rf'Halo {halo_index} (Mass: $10^{{{log_halomass:.1f}}}$ $\mathrm{{M}}_{{\odot}}$, {Lbox} Mpc, {AGN_info})')
    plt.xlabel('X [Mpc]', fontdict=font_label)
    plt.ylabel('Y [Mpc]', fontdict=font_label)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.show()
    plt.savefig(f'{save_path}/{halo_index}_{Lbox}_{AGN_info}_DM_map_{Lbox}.png', dpi = 400)
    plt.close()
    

    # Calculate DM-b relation
    bin_centers, mean_DM, median_DM, lower_bound, upper_bound = calculate_DM_from_column_density(
        column_density_map, halo['halo_center'], halo['Halo_RV'], 100)
    
    # Plot and save DM-b relation
    plt.plot(bin_centers, mean_DM, '-', label='Log Mean Curve')
    plt.plot(bin_centers, median_DM, '--', label='Median Curve')
    plt.fill_between(bin_centers, lower_bound, upper_bound, color='gray', alpha=0.3, label='3-$\sigma$ Error bands')
    plt.axvline(x=HaloRV, color='r', linestyle='--', label=f'HaloRV: {HaloRV:.1f} kpc')
    #plt.title(f'Halo {halo_index} - DM-b Relation')
    plt.xlabel('b [kpc]', fontdict=font_label)
    plt.ylabel('DM [pc cm$^{-3}$]', fontdict=font_label)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(loc='best', bbox_transform=plt.gcf().transFigure, fontsize='small')  # 自动寻找空白区域
    plt.yscale("log")
    plt.savefig(f'{save_path}/{halo_index}_{Lbox}_{AGN_info}_dm_b_relation.png', dpi = 400)
    plt.show()
    plt.close()

    # Save to HDF5
    file_path = f'{save_path}/DM_map_Halo{halo_index}_{Lbox}_{AGN_info}.h5'
    save_to_hdf5(file_path, x_bins, y_bins, column_density_map, bin_centers, mean_DM, median_DM, lower_bound, upper_bound, halo)


def plot_halo_maps(halo_data, save_path, Lbox=500, AGN_info="n"):
    num_cores = multiprocessing.cpu_count()
    process_id = 0
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # 确保每个进程只处理一个质量区间
    mass_bins = ['3.16e+13-3.16e+14', '3.16e+14-3.16e+15']
    if rank < len(mass_bins):
        mass_bin = mass_bins[rank]
        if mass_bin in halo_data:
            for halo_key, halo in halo_data[mass_bin].items():
                try:
                    process_halo(halo_key, halo, save_path, Lbox, AGN_info, process_id, num_cores // size)
                except Exception as e:
                    print(f"Error processing {halo_key} in mass bin {mass_bin}: {e}")
                process_id += 1
    else:
        print(f"Rank {rank} has no task assigned.")

##############质量区间的MPI并行###################
def plot_halo_maps(halo_data, save_path, Lbox=500, AGN_info="n"):
    num_cores = multiprocessing.cpu_count()
    num_cores = 30
    process_id = 0
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # 确保每个进程只处理一个质量区间
    #mass_bins = ['3.16e+10-3.16e+11', '3.16e+11-3.16e+12', '3.16e+12-3.16e+13', '3.16e+13-3.16e+14', '3.16e+14-3.16e+15']
    #mass_bins = ['3.16e+13-3.16e+14', '3.16e+14-3.16e+15']
    mass_bins = ['3.16e+14-3.16e+15']
    if rank < len(mass_bins):
        mass_bin = mass_bins[rank]
        if mass_bin in halo_data:
            for halo_key, halo in halo_data[mass_bin].items():
                try:
                    process_halo(halo_key, halo, save_path, Lbox, AGN_info, process_id, num_cores // size)
                except Exception as e:
                    print(f"Error processing {halo_key} in mass bin {mass_bin}: {e}")
                process_id += 1
    else:
        print(f"Rank {rank} has no task assigned.")

############## 基于Halo的MPI并行 ###################
def plot_halo_maps(halo_data, save_path, Lbox=500, AGN_info="n", target_halo_keys = []):
    num_cores = multiprocessing.cpu_count()
    num_cores = 60
    process_id = 0
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    print(f"MPI rank size: {size}")
    mass_bins_to_process = ['3.16e+12-3.16e+13', '3.16e+13-3.16e+14', '3.16e+14-3.16e+15']
    # 将所有halo数据收集到一个列表中
    all_halos = []
    if target_halo_keys == []:
        for mass_bin, halos in halo_data.items():
            if mass_bin in mass_bins_to_process:
                for halo_key in halos.keys():
                    all_halos.append((mass_bin, halo_key, AGN_info))
    else:
        for mass_bin, halos in halo_data.items():
            if mass_bin in mass_bins_to_process:
                for halo_key in halos.keys():
                    if halo_key in target_halo_keys:
                        all_halos.append((mass_bin, halo_key, AGN_info))
    
    print(f"tot_halo_num:{len(all_halos)}")
    print(f"all_halos:{all_halos}")
    sys.stdout.flush
    #with h5py.File(f'{save_path}/halos_data_specific.h5', 'w', driver='mpio', comm=comm) as hf:  #,
    for i, (mass_bin, halo_key, AGN_info) in enumerate(all_halos):
        if i % size == rank:
        #if i % size == rank:
            if AGN_info == "n":
                if mass_bin in halo_data and halo_key in halo_data[mass_bin]:
                    halo = halo_data[mass_bin][halo_key]
                    process_halo(halo_key, halo, [], save_path, Lbox, "n", i, num_cores)
                    #except Exception as e:
                    #    print(f"Error processing {halo_key} in mass bin {mass_bin} (noAGN): {e}")
            else:
                if mass_bin in halo_data and halo_key in halo_data[mass_bin]:
                    halo = halo_data[mass_bin][halo_key]   
                    process_halo(halo_key, halo, [], save_path, Lbox, "f", i, num_cores)
                    #except Exception as e:
                        #print(f"Error processing {halo_key} in mass bin {mass_bin} (AGN): {e} {i}")
    print(f"Rank {rank} has finished its assigned tasks.")
##############Halo数据的MPI并行###################
def plot_halo_maps_halos(halo_data_noagn, halo_data_agn, save_path_noagn, save_path_agn, Lbox=500):
    num_cores = multiprocessing.cpu_count()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    print(f"MPI rank size: {size}")
    
    mass_bins_to_process = ['3.16e+14-3.16e+15']

    all_halos = []
    for mass_bin, halos in halo_data_noagn.items():
        if mass_bin in mass_bins_to_process:
            for halo_key in halos.keys():
                all_halos.append((mass_bin, halo_key, "noagn"))
    
    for mass_bin, halos in halo_data_agn.items():
        if mass_bin in mass_bins_to_process:
            for halo_key in halos.keys():
                all_halos.append((mass_bin, halo_key, "agn"))
    
    print(f"Total halo count: {len(all_halos)}")
    
    # 打开 HDF5 文件并使用 MPI 并行写入模式
    with h5py.File(f'{save_path_noagn}/halos_data.h5', 'w', driver='mpio', comm=comm) as hf:
        for i, (mass_bin, halo_key, agn_info) in enumerate(all_halos):
            if i % size == rank:
                if agn_info == "noagn":
                    if mass_bin in halo_data_noagn and halo_key in halo_data_noagn[mass_bin]:
                        halo = halo_data_noagn[mass_bin][halo_key]
                        process_halo(halo_key, halo, hf, Lbox, "n", i, num_cores)
                else:
                    if mass_bin in halo_data_agn and halo_key in halo_data_agn[mass_bin]:
                        halo = halo_data_agn[mass_bin][halo_key]
                        process_halo(halo_key, halo, hf, Lbox, "f", i, num_cores)


haloinfo_100_noAGN, haloinfo_100_AGN, haloinfo_500_noAGN, haloinfo_100_noAGN_max, haloinfo_100_AGN_max = load_halo_data(directory_path)
#top_halos_500_noAGN = get_top_n_halos(haloinfo_500_noAGN)
#num_cores = multiprocessing.cpu_count() 
#print(f"num_cores: {num_cores}")
#sys.stdout.flush()

#plot_halo_maps(top_halos_500_noAGN, save_path, 500, "n")


#top_halos_100_AGN = get_top_n_halos_index(haloinfo_100_AGN)
#num_cores = multiprocessing.cpu_count() 
#print(f"num_cores: {num_cores}")
#sys.stdout.flush()

#plot_halo_maps_rest(top_halos_100_AGN, save_path_100f, 100, "f")


#top_halos_100_noAGN = get_top_n_halos_mass(haloinfo_100_noAGN)

#target_halo_keys_noAGN = ['halo_0', 'halo_1', 'halo_886']
target_halo_keys_noAGN = ['halo_0', 'halo_1', 'halo_886']
target_halo_keys_max_noAGN = ['halo_222']
target_halo_keys_AGN = ['halo_0', 'halo_1', 'halo_1000']
target_halo_keys_max_AGN = ['halo_223']
specific_halos_100_noAGN = get_specific_halos_combined(haloinfo_100_noAGN, haloinfo_100_noAGN_max, target_halo_keys_noAGN , target_halo_keys_max_noAGN)
specific_halos_100_AGN = get_specific_halos_combined(haloinfo_100_AGN, haloinfo_100_AGN_max, target_halo_keys_AGN, target_halo_keys_max_AGN)

noAGN_keys = list(set(target_halo_keys_noAGN + target_halo_keys_max_noAGN))

AGN_keys = list(set(target_halo_keys_AGN + target_halo_keys_max_AGN))

#top_halos_100_AGN, top_halos_100_noAGN = get_top_n_halos_index_common(haloinfo_100_AGN, haloinfo_100_noAGN)
#top_halos_100_AGN, top_halos_100_noAGN = get_top_n_halos_nearest_common(haloinfo_100_AGN, haloinfo_100_noAGN)
# 打印 CPU 核心数
num_cores = multiprocessing.cpu_count() 
#num_cores = 70
print(f"num_cores: {num_cores}")
sys.stdout.flush()
print()
# 绘制 Halo 图像
h = 0.67742
#plot_halo_maps(top_halos_100_AGN, save_path_100f, 100, "f")

# 示例使用
#plot_halo_maps(top_halos_100_AGN, save_path_100f, 100, "f")
#plot_halo_maps(top_halos_100_noAGN, save_path_100n, 100, "n")
#   plot_halo_maps(specific_halos_100_noAGN , save_path_100n, 100, "n", noAGN_keys)
plot_halo_maps(specific_halos_100_AGN, save_path_100f, 100, "f", AGN_keys)

#plot_halo_maps_halos(top_halos_100_noAGN, top_halos_100_AGN, save_path_100n, save_path_100f, 100)
