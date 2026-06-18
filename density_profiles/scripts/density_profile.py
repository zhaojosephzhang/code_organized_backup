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
import time
from scipy.spatial import cKDTree
import numpy as np
import random

##################################
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24
MsunTog = 1.988*10**33
h = 0.67742
Mu_e = 1.167
Mu_H = 1.3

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




def get_nearby_grid_indices(halo_center, grid_size, box_size):
    grid_x, grid_y, grid_z = calculate_grid_coordinates(halo_center, grid_size, box_size)
    search_grid_indices = []
    for dz in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                x = (grid_x + dx) % grid_size[0]  # 处理周期性边界条件
                y = (grid_y + dy) % grid_size[1]
                z = (grid_z + dz) % grid_size[2]
                grid_index = calculate_grid_index(x, y, z, grid_size)
                search_grid_indices.append(grid_index)
    
    return search_grid_indices




def calculate_grid_coordinates(position, grid_size, box_size):
    # 根据数据点的位置计算其所在网格的坐标
    x, y, z = position
    grid_x = int((x % box_size) / (box_size / grid_size[0]))
    grid_y = int((y % box_size) / (box_size / grid_size[1]))
    grid_z = int((z % box_size) / (box_size / grid_size[2]))
    return grid_x, grid_y, grid_z

def calculate_grid_index(grid_x, grid_y, grid_z, grid_size):
    # 根据网格坐标计算网格索引
    return int(grid_x + grid_size[0] * (grid_y + grid_size[1] * grid_z))

def create_grid_indices(data, grid_size, boxsize):
    num_grids = int(np.prod(grid_size))
    grid_indices = {particle_type: {} for particle_type in ["sphpos", "dmpos", "starpos"]}
    
    for particle_type in ["sphpos", "dmpos", "starpos"]:
        positions = np.array(data[particle_type]) * h  # 确保positions是NumPy数组
        for i in range(num_grids):
            grid_indices[particle_type][i] = []

        for idx, pos in enumerate(positions):
            if idx % 10000000 == 0:
                print(f"Processing particle type: {particle_type}, Index: {idx}")
                sys.stdout.flush()
            #print(f"pos, grid_size, boxsize: {pos, grid_size, boxsize}")
            grid_x, grid_y, grid_z = calculate_grid_coordinates(pos, grid_size, boxsize)
            grid_index = calculate_grid_index(grid_x, grid_y, grid_z, grid_size)
            #print(f"grid_index: {grid_index}")
            grid_indices[particle_type][grid_index].append(idx)

    return grid_indices


#def create_grid_indices(data, grid_size, box_size):
#    grid_size = [int(gs) for gs in grid_size]  # Ensure grid_size contains integers
#    grid_indices = {particle_type: [[] for _ in range(np.prod(grid_size))] for particle_type in ["sphpos", "dmpos", "starpos"]}
    
#    for particle_type in ["sphpos", "dmpos", "starpos"]:
#        positions = np.array(data[particle_type]) * 0.6774
#        for idx, pos in enumerate(positions):
#            if idx % 10000 == 0:
#                print(f"Processing particle type: {particle_type}, Index: {idx}")
#                sys.stdout.flush()
#            grid_x, grid_y, grid_z = calculate_grid_coordinates(pos.reshape(1, -1), grid_size, box_size)
#            grid_index = calculate_grid_index(grid_x[0], grid_y[0], grid_z[0], grid_size)
#            grid_indices[particle_type][grid_index].append(idx)
    
#    return grid_indices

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
    log_data = np.log(data)

    # 计算上下限
    percentiles = [16, 84]  # 16th and 84th percentiles
    percentile_values = np.percentile(log_data, percentiles, axis=0)

    # 上下限曲线
    lower_bound_curve = percentile_values[0]
    upper_bound_curve = percentile_values[1]

    return np.exp(lower_bound_curve), np.exp(upper_bound_curve)

def format_mass_range(mass_range_key):
    # 分割mass_range_key到两部分
    parts = mass_range_key.split('-')
    
    # 将每部分转换为科学计数法并取对数，然后构造LaTeX格式的字符串
    formatted_parts = [r'10^{' + f"{round(math.log10(float(part)),1)}" + '}' for part in parts]
    
    # 将转换后的部分再次组合
    return '-'.join(formatted_parts)

def process_halo_block(selected_indicies, data_entry, HaloRV, HaloMV, Lbox, Grid_idx, grid_size, Xbins):
    mH = 1.67*10**-24
    MpcTocm = 3.08567758*10**24
    MsunTog = 1.988*10**33
    profiles_block = {}
    Data_local_idx = {} 
    halo_coords = {}
    particle_type = ['sphpos', 'dmpos', 'starpos']
    # 找到每个Halo附近的粒子
    for j in selected_indicies:
        if j < len(data_entry["halopos"]) and HaloRV[j]!=0:  # 确保不超出halopos的长度
            halo_center = data_entry["halopos"][j]*h
            search_grid_indices = get_nearby_grid_indices(halo_center, grid_size, Lbox)
            for particle in particle_type:
                Data_local_idx[particle] = [Grid_idx[particle][m] for m in search_grid_indices]
                Data_local_idx[particle]  = [item for sublist in Data_local_idx[particle] for item in sublist]
            sphpos_local = data_entry["sphpos"][Data_local_idx["sphpos"]]*h
            dmpos_local = data_entry["dmpos"][Data_local_idx["dmpos"]]*h
            starpos_local = data_entry["starpos"][Data_local_idx["starpos"]]*h
            smoothlen_local = data_entry["smoothlen"][Data_local_idx["sphpos"]]
            f_e = data_entry["n_e"][Data_local_idx["sphpos"]]
            idx_sph, dist_sph = find_particles_within_RV_sph(sphpos_local, halo_center, 3.5 * HaloRV[j], Lbox)
            idx_DM, dist_DM = find_particles_within_RV(dmpos_local, halo_center, 3.5 * HaloRV[j], Lbox)
            idx_star, dist_star = find_particles_within_RV(starpos_local, halo_center, 3.5 * HaloRV[j],Lbox)
            new_sphpos = np.zeros_like(data_entry['sphpos'])
            new_dmpos = np.zeros_like(data_entry['dmpos'])
            new_starpos = np.zeros_like(data_entry['starpos'])
            for q in range(len(idx_sph)):
                if idx_sph[q] <= len(data_entry['sphpos']):
                    new_sphpos[idx_sph[q]] = data_entry['sphpos'][idx_sph[q]]
                if idx_sph[q] > len(data_entry['sphpos']):
                    new_sphpos[idx_sph[q]-len(data_entry['sphpos'])] = np.mod(data_entry['sphpos'][idx[j]-len(data_entry['sphpos'])] - halo_center + Lbox/2, Lbox) - Lbox/2 + halo_center
                    idx_sph[q] = idx_sph[q] - len(data_entry['sphpos'])
            sphmass_near = data_entry["sphmass"][list(idx_sph)]
            dmmass_near = data_entry["dmmass"][list(idx_DM)]
            starmass_near = data_entry["starmass"][list(idx_star)]
            f_e_near = data_entry["n_e"][list(idx_sph)]
            new_sphpos_local = new_sphpos[list(idx_sph)]
            new_dmpos_local = new_dmpos[list(idx_DM)]
            new_starpos_local = new_starpos[list(idx_star)]
           
            halo_coords[j] = {
                "sphlogr": np.log10(dist_sph),
                "dmlogr": np.log10(dist_DM),
                "starlogr": np.log10(dist_star),
                "sphidx": idx_sph,
                "dmidx": idx_DM,
                "staridx": idx_star,
                "sphpos": new_sphpos_local,
                "dmpos": new_dmpos_local ,
                "starpos": new_starpos_local,
                "smoothlen": smoothlen_local,
                "sphmass": sphmass_near,
                "dmmass": dmmass_near,
                "starmass": starmass_near,
                "f_e": f_e_near,
                "haloidx": j
            }
            # Density profile calculation
            mshell_sph = np.histogram(halo_coords[j]["sphlogr"], bins=Xbins, weights=1e10 * sphmass_near)[0]
            mshell_dm = np.histogram(halo_coords[j]["dmlogr"], bins=Xbins, weights=1e10 * dmmass_near)[0]
            mshell_star = np.histogram(halo_coords[j]["starlogr"], bins=Xbins, weights=1e10 * starmass_near)[0]
            neshell_sph = np.histogram(halo_coords[j]["sphlogr"], bins=Xbins, weights=1e10 * np.float64(sphmass_near*f_e_near)/mH*MsunTog)[0]
            vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
            vshell = (np.roll(vshell, -1) - vshell)[0:-1]
            # Calculate density profiles for SPH, DM, and Stars
            profiles_block[j] = {
                "sphrho": mshell_sph / vshell,
                "dmrho": mshell_dm / vshell,
                "starrho": mshell_star / vshell,
                "ne": neshell_sph/ vshell/(MpcTocm)**3,
                "NFW": NFW(np.power(10, Xbins[:-1]), HaloRV[j], HaloMV[j]),
                "Modified_NFW": Modified_NFW(np.power(10, Xbins[:-1]), HaloRV[j], HaloMV[j]),
                "Halo_RV": HaloRV[j],
                "Halo_MV": HaloMV[j]
            }
    return profiles_block, halo_coords

def log_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    log_mean = np.nanmean(np.log(arr), axis=0)
    return np.exp(log_mean)

# 提取文件名中的信息生成box_size_labels
def extract_box_size_labels(filename):
    labels = []
    Box_size = []
    Feedback_info = []
    parts = filename.split('_')
    box_size = parts[1]
    Box_size.append(box_size)
    feedback_info = parts[3].split('.')[0] if len(parts) > 3 else "noAGN"
    Feedback_info.append(feedback_info)
    label = f"{box_size} Mpc ({feedback_info})"
    labels.append(label)      
    return box_size, feedback_info, label

def hdf5_data_generator(data_filenames, halo_filenames, chunk_size=5000000):
    assert len(data_filenames) == len(halo_filenames), "Data and Halo filenames lists should have the same length."
    data_content = {}
    halo_content = {}
    for i, (data_file, halo_file) in enumerate(zip(data_filenames, halo_filenames)):
        with h5py.File(data_file, "r") as data_hf, h5py.File(halo_file, "r") as halo_hf:
            # 从data文件读取数据
            data_content.setdefault(i, {}) 
            halo_content.setdefault(i, {}) 
            for key in data_hf["data"].keys():
                if isinstance(data_hf["data"][key], h5py.Dataset):
                    dataset = data_hf["data"][key]
                    if dataset.size > chunk_size:
                        data_content[i][key] = [dataset[j:j+chunk_size].astype(np.float32) for j in range(0, dataset.size, chunk_size)]
                    else:
                        data_content[i][key] = dataset[:].astype(np.float32)
                else:
                    data_content[i][key] = data_hf["data"][key].value

            # 从halo文件读取数据
            for key in halo_hf.keys():
                if isinstance(halo_hf[key], h5py.Dataset):
                    dataset = halo_hf[key]
                    if dataset.size > chunk_size:
                        halo_content[i][key] = [dataset[j:j+chunk_size].astype(np.float32) for j in range(0, dataset.size, chunk_size)]
                    else:
                        halo_content[i][key] = dataset[:].astype(np.float32)
                else:
                    halo_content[i][key] = halo_hf[key].value
        yield data_content, halo_content
        
def hdf5_data_generator(data_filenames, halo_filenames, chunk_size=5000000):
    assert len(data_filenames) == len(halo_filenames), "Data and Halo filenames lists should have the same length."
    data_content = {}
    halo_content = {}
    for i, (data_file, halo_file) in enumerate(zip(data_filenames, halo_filenames)):
        with h5py.File(data_file, "r") as data_hf, h5py.File(halo_file, "r") as halo_hf:
            # 从data文件读取数据
            data_content.setdefault(i, {})
            halo_content.setdefault(i, {})
            for key in data_hf["data"].keys():
                if isinstance(data_hf["data"][key], h5py.Dataset):
                    dataset = data_hf["data"][key]
                    if dataset.size > chunk_size:
                        data_content[i][key] = [dataset[j:j+chunk_size].astype(np.float32) for j in range(0, dataset.size, chunk_size)]
                    else:
                        data_content[i][key] = dataset[:].astype(np.float32)
                else:
                    data_content[i][key] = data_hf["data"][key][()]

            # 从halo文件读取数据
            for key in halo_hf.keys():
                if isinstance(halo_hf[key], h5py.Dataset):
                    dataset = halo_hf[key]
                    if dataset.size > chunk_size:
                        halo_content[i][key] = [dataset[j:j+chunk_size].astype(np.float32) for j in range(0, dataset.size, chunk_size)]
                    else:
                        halo_content[i][key] = dataset[:].astype(np.float32)
                else:
                    halo_content[i][key] = halo_hf[key][()]

        # 合并chunked数据
        for key in data_content[i].keys():
            if isinstance(data_content[i][key], list):
                data_content[i][key] = np.concatenate(data_content[i][key])

        for key in halo_content[i].keys():
            if isinstance(halo_content[i][key], list):
                halo_content[i][key] = np.concatenate(halo_content[i][key])

        yield data_content, halo_content

def save_halo_info_and_profiles(Halo_Information, all_profiles, box_size, feedback_info, directory_path):
    # 定义文件路径
    Halo_info_name = f"haloinfo_{box_size}_{feedback_info}.h5"
    all_profile_name = f"all_profile_{box_size}_{feedback_info}.h5"
    Halo_info_path = os.path.join(directory_path, Halo_info_name)
    all_profile_path = os.path.join(directory_path, all_profile_name)
    
    # 删除已存在的文件
    if os.path.exists(Halo_info_path):
        os.remove(Halo_info_path)
    if os.path.exists(all_profile_path):
        os.remove(all_profile_path)
    
    # 保存 Halo_Information
    with h5py.File(Halo_info_path, 'w') as f:
        for sub_key, sub_value in Halo_Information.items():
            if isinstance(sub_value, (list, tuple, np.ndarray)):
                f.create_dataset(str(sub_key), data=sub_value)
            elif isinstance(sub_value, dict):
                sub_group = f.create_group(str(sub_key))
                for sub_sub_key, sub_sub_value in sub_value.items():
                    if isinstance(sub_sub_value, (list, tuple, np.ndarray)):
                        sub_group.create_dataset(str(sub_sub_key), data=sub_sub_value)
                    elif isinstance(sub_sub_value, dict):
                        sub_sub_group = sub_group.create_group(str(sub_sub_key))
                        for sub_sub_sub_key, sub_sub_sub_value in sub_sub_value.items():
                            if isinstance(sub_sub_sub_value, (list, tuple, np.ndarray)):
                                if sub_sub_sub_key in sub_sub_group:
                                    del sub_sub_group[sub_sub_sub_key]
                                sub_sub_group.create_dataset(str(sub_sub_sub_key), data=sub_sub_sub_value)
                            else:
                                sub_sub_group.attrs[str(sub_sub_sub_key)] = sub_sub_sub_value
                    else:
                        sub_group.attrs[str(sub_sub_key)] = sub_sub_value
            else:
                f.attrs[str(sub_key)] = sub_value
                    
    # 保存对应的 all_profiles
    with h5py.File(all_profile_path, 'w') as f:
        for sub_key, sub_value in all_profiles.items():
            if isinstance(sub_value, (list, tuple, np.ndarray)):
                f.create_dataset(str(sub_key), data=sub_value)
            elif isinstance(sub_value, dict):
                sub_group = f.create_group(str(sub_key))
                for sub_sub_key, sub_sub_value in sub_value.items():
                    if isinstance(sub_sub_value, (list, tuple, np.ndarray)):
                        sub_group.create_dataset(str(sub_sub_key), data=sub_sub_value)
                    elif isinstance(sub_sub_value, dict):
                        sub_sub_group = sub_group.create_group(str(sub_sub_key))
                        for sub_sub_sub_key, sub_sub_sub_value in sub_sub_value.items():
                            if isinstance(sub_sub_sub_value, (list, tuple, np.ndarray)):
                                if sub_sub_sub_key in sub_sub_group:
                                    del sub_sub_group[sub_sub_sub_key]
                                sub_sub_group.create_dataset(str(sub_sub_sub_key), data=sub_sub_sub_value)
                            else:
                                sub_sub_group.attrs[str(sub_sub_sub_key)] = sub_sub_sub_value
                    else:
                        sub_group.attrs[str(sub_sub_key)] = sub_sub_value
            else:
                f.attrs[str(sub_key)] = sub_value

    print(f"Data storing part for Haloinfo_{box_size}")
    print(f"Data storing part for profile_{box_size}")
    sys.stdout.flush()
directory_path = "/sqfs/work/hp230089/z6b340/results/"

# 列出文件夹中的所有文件
file_list = [
             "data_25_020_fiducial.h5", "halo_25_020_fiducial.h5"
             #"data_50_020_fiducial.h5", "halo_50_020_fiducial.h5",
             #"data_50_020_noAGN.h5", "halo_50_020_noAGN.h5"
             #"data_100_100.h5", "halo_100_100.h5",
             #"data_500_024.h5", "halo_500_024.h5"
            ]

# 列出文件夹中的所有文件
#file_list = [
             #"data_25_020_fiducial.h5", "halo_25_020_fiducial.h5",
             #"data_50_020_fiducial.h5", "halo_50_020_fiducial.h5",
             #"data_50_020_noAGN.h5", "halo_50_020_noAGN.h5"
             #"data_100_020_fiducial.h5", "halo_100_020_fiducial.h5",
             #"data_100_020_noAGN.h5", "halo_100_020_noAGN.h5"
            # "data_100_100.h5", "halo_100_100.h5"
#             "data_500_024.h5", "halo_500_024.h5"
#            ]

#Boxsize = [25,50,50,100,500]
#Boxsize = [25,50,50]
#Boxsize = [100,100]
Boxsize = [25]
# 根据文件名过滤得到Data和Halo文件
data_files = [file for file in file_list if "data" in file]
halo_files = [file for file in file_list if "halo" in file]

# 排序文件，确保顺序一致
data_files.sort()
halo_files.sort()   

# 为文件创建完整路径
Data_filepaths = [directory_path + file for file in data_files]
Halo_filepaths = [directory_path + file for file in halo_files]

Data_filenames = [file for file in data_files]
Halo_filenames = [file for file in halo_files]

print(Data_filepaths, Halo_filepaths)
sys.stdout.flush()

# 读取HDF5文件


# 使用迭代器读取数据和halo内容
generator = hdf5_data_generator(Data_filepaths, Halo_filepaths)   


# 定义不同质量范围
mass_ranges = [
    (10**10.5, 10**11.5),   # 质量范围 10^12 M_sun 到 10^12 M_sun
    (10**11.5, 10**12.5),   # 质量范围 10^13 M_sun 到 10^13 M_sun
    (10**12.5, 10**13.5),   # 质量范围 10^14 M_sun 到 10^14 M_sun
    (10**13.5, 10**14.5),   # 质量范围 10^14 M_sun 到 10^15 M_sun
    (10**14.5, 10**15.5),   # 质量范围 10^15 M_sun 到 10^16 M_sun
]
# 存储每个质量范围所选的索引的字典
selected_indices_dict = {}
Halo_Information = {}
mass_range_key_total = {}
all_profiles = {}
Grid_indices = {} 
Grid_size = []
processed_halos = 0

Boxsize_Labels = []
Halo_info_filename = []
Halo_info_path = []
all_profile_path = []

for data_content, halo_content in generator:
    mass_range_key_total = {}
    total_snapfiles = len(data_content)
    print(f"tot_snapfile: {total_snapfiles}")
    sys.stdout.flush()

for i in range(total_snapfiles):
    Grid_size.append([Boxsize[i]/5, Boxsize[i]/5, Boxsize[i]/5])
    Grid_indices[i] = create_grid_indices(data_content[i], Grid_size[i], Boxsize[i])

for i in range(total_snapfiles):
    selected_indices_dict.setdefault(i, {})
    Halo_Information.setdefault(i, {})
    total_halos_temp = len(data_content[i]["halopos"])
    print(f"Total halos in snapfile {i+1}: {total_halos_temp}")
    total_halos = sum([len(data_content[i]["halopos"]) for i in range(total_snapfiles)])
    print(f"total_halos: {total_halos}")
    sys.stdout.flush()
    print(f"data_content_len: {len(data_content)}")
    mass_range_key_total.setdefault(i, {}) 
    all_profiles.setdefault(i, {}) 
    for k, mass_range in enumerate(mass_ranges):
        min_mass, max_mass = mass_range
        selected_indices_range = []

        for j in range(total_halos_temp):
            halo_mass = halo_content[i]["Halomass"][j]*1e10

            if min_mass <= halo_mass <= max_mass:
                selected_indices_range.append(j)

        # 随机选择200个索引
        if len(selected_indices_range) > 500:
            selected_indices_range = random.sample(selected_indices_range, 500)

        # 存储选取的索引到字典中
        mass_range_key = f"{min_mass:.2e}-{max_mass:.2e}"
        mass_range_key_total[i][k] = mass_range_key
        selected_indices_dict[i][mass_range_key] = selected_indices_range
        print(f"Selected {len(selected_indices_range)} halos in mass range {min_mass:.2e} - {max_mass:.2e}")

    # 遍历选取的索引并处理相应的halo
    halo_tot_usingtocal = sum([len(selected_indices_dict[i][x]) for q, x in mass_range_key_total[i].items()])
    start_time = time.time()
    Halo_cal_num = 0
    Xbins_tot = []
    Xpoints_tot = []
    Xbins_log = np.logspace(-2, 1, num=4)
    # 计算每一份的大小
    interval_sizes = np.diff(Xbins_log)
    # 创建一个新的数组来存储均等分成5个bin的结果
    Xbins_log_extended = []
    for mass_range_key, selected_indices_range in selected_indices_dict[i].items():
        if len(selected_indices_range) != 0: 
            for kk in range(len(Xbins_log) - 1):
                start_value = Xbins_log[kk]
                end_value = Xbins_log[kk + 1]
                interval_size = interval_sizes[kk]

                # 使用np.logspace来创建均等的log bin
                sub_bins = np.linspace(start_value, start_value + interval_size, num=10)
                Xbins_log_extended.extend(sub_bins[:-1])
            Xbins = np.log10(np.array(Xbins_log_extended[0:20]))
            Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2
            Xbins_tot.append(Xbins)
            Xpoints_tot.append(Xpoints)
        else:
            Xbins = []
            Xpoints = []
        block_profiles, halo_info_selected = process_halo_block(selected_indices_range, data_content[i], halo_content[i]["HaloRV"], halo_content[i]["HaloMV"], Boxsize[i], Grid_indices[i], Grid_size[i], Xbins)
        
        for j in selected_indices_range:
            # 处理 halo_content[i]["HaloRV"][j] 和 data_content[i]["halopos"][j]
            # 获取当前处理的 halo 的数据
            halo_rv = halo_content[i]["HaloRV"][j]
            halo_pos = data_content[i]["halopos"][j]
            # 设置 mass_range_key 对应的 all_profiles
            if mass_range_key not in all_profiles[i]:
                all_profiles[i][mass_range_key] = {}
                Halo_Information[i][mass_range_key] = {}
            if halo_content[i]["HaloRV"][j]!=0:
                all_profiles[i][mass_range_key][j] = block_profiles[j]
                Halo_Information[i][mass_range_key][j] = halo_info_selected[j]
        elapsed_time = time.time() - start_time
        if len(selected_indices_range) != 0: 
            average_time_per_halo = elapsed_time / (len(selected_indices_range))
            remaining_time = (halo_tot_usingtocal - len(selected_indices_range)) * average_time_per_halo

            hours, remainder = divmod(remaining_time, 3600)
            minutes, seconds = divmod(remainder, 60)
            print(f"Processed snapfile {i+1}/{total_snapfiles}, halo {len(selected_indices_range)+1}/{halo_tot_usingtocal}. Estimated remaining time: {hours:.0f} hours {minutes:.0f} minutes {seconds:.2f} seconds.")
            print(all_profiles[i][mass_range_key][j]["sphrho"])
            sys.stdout.flush()

    box_size, feedback_info, box_size_labels = extract_box_size_labels(Data_filenames[i])
    #Boxsize.append(box_size)
    Boxsize_Labels.append(box_size_labels)
    Halo_info_name = "haloinfo_{}_{}.h5".format(box_size, feedback_info)
    all_profile_name = "all_profile_{}_{}.h5".format(box_size, feedback_info)
    new_path = os.path.join(directory_path, Halo_info_name)
    new_path2 = os.path.join(directory_path, all_profile_name)
    Halo_info_path.append(new_path)
    all_profile_path.append(new_path2)
    print("########################")
    print(f"Halo_info_path: {Halo_info_path}")
    print("########################")
    sys.stdout.flush()
    save_halo_info_and_profiles(Halo_Information[i], all_profiles[i], box_size, feedback_info, directory_path)
    if i == total_snapfiles -1:
        print("finished the Data storing part")
        sys.stdout.flush()
    mass_intervals_keys = list(selected_indices_dict[i].keys())
    for k, mass_range_key in enumerate(all_profiles[i].keys()):
        formatted_key = format_mass_range(mass_range_key)
        plt.figure(figsize=(8, 6))
        plt.title(f'Electron Density Profile (full) - Data {i + 1} - Mass Range ${formatted_key}$')
        density_data_list = []
        for j in Halo_Information[i][mass_range_key].keys():
            normalized_r = np.power(10, Xpoints_tot[k]) / halo_content[i]["HaloRV"][j]
            sphrho = all_profiles[i][mass_range_key][j]["sphrho"]
            profile_ne = Mu_e*sphrho/ (mH * Mu_H)*MsunTog/(MpcTocm)**3
            density_data_list.append(profile_ne)

            plt.plot(np.power(10, Xpoints_tot[k]), profile_ne, alpha = 0.1, color = 'k',  linewidth=0.5)
            plt.xscale("log")
            plt.yscale("log")
        density_data_array = np.array(density_data_list)
        median_curve = np.median(density_data_array, axis=0)
        linear_mean_curve = np.mean(density_data_array, axis=0)
        log_mean_curve = log_mean_without_zeros(density_data_array)
        std_curve_lower, std_curve_upper = calculate_error_bands(density_data_array)
        plt.plot(np.power(10, Xpoints_tot[k]), median_curve, label='Median Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), linear_mean_curve, label='Linear Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), log_mean_curve, label='Log Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_lower, label='1-sigma Std', color='red', linestyle="dashed")
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_upper, label='1-sigma Std', color='red', linestyle="dashed")
        plt.xlabel(r"log$_{10}$ r [Mpc]", fontsize=17)
        plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]", fontsize=17)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=13)
        plt.savefig(f"Electron_Density_Box_full{box_size} {formatted_key}.png", bbox_inches="tight", dpi=400)
        plt.close()
        
        ###########according to fe
        plt.figure(figsize=(8, 6))
        plt.title(f'Electron Density Profile (fe) - Data {i + 1} - Mass Range ${formatted_key}$')
        density_data_list = []
        for j in Halo_Information[i][mass_range_key].keys():
            normalized_r = np.power(10, Xpoints_tot[k]) / halo_content[i]["HaloRV"][j]
            profile_ne = all_profiles[i][mass_range_key][j]["ne"]
            density_data_list.append(profile_ne)

            plt.plot(np.power(10, Xpoints_tot[k]), profile_ne, alpha = 0.1, color = 'k',  linewidth=0.5)
            plt.xscale("log")
            plt.yscale("log")
        density_data_array = np.array(density_data_list)
        median_curve = np.median(density_data_array, axis=0)
        linear_mean_curve = np.mean(density_data_array, axis=0)
        log_mean_curve = log_mean_without_zeros(density_data_array )
        std_curve_lower, std_curve_upper = calculate_error_bands(density_data_array)
        plt.plot(np.power(10, Xpoints_tot[k]), median_curve, label='Median Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), linear_mean_curve, label='Linear Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), log_mean_curve, label='Log Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_lower, label='1-sigma Std', color='red', linestyle="dashed")
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_upper, label='1-sigma Std', color='red', linestyle="dashed")
        plt.xlabel(r"log$_{10}$ r [Mpc]", fontsize=17)
        plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]", fontsize=17)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=13)
        plt.savefig(f"Electron_Density_Box_fe_{box_size} {formatted_key}.png", bbox_inches="tight", dpi=400)
        plt.close()

        #############Star
        plt.figure(figsize=(8, 6))
        plt.title(f'Gas Density Profile - Data {i + 1} - Mass Range ${formatted_key}$')
        density_data_list = []
        for j in Halo_Information[i][mass_range_key].keys():
            normalized_r = np.power(10, Xpoints_tot[k]) / halo_content[i]["HaloRV"][j]
            sphrho = all_profiles[i][mass_range_key][j]["sphrho"]
            profile_rho = sphrho/(1000)**3
            density_data_list.append(profile_rho)

            plt.plot(np.power(10, Xpoints_tot[k]), profile_rho, alpha = 0.1, color = 'k',  linewidth=0.5)
            plt.xscale("log")
            plt.yscale("log")
        density_data_array = np.array(density_data_list)
        density_data_array_logc = density_data_array.copy()
        median_curve = np.median(density_data_array, axis=0)
        linear_mean_curve = np.mean(density_data_array, axis=0)
        log_mean_curve = log_mean_without_zeros(density_data_array_logc)
        std_curve_lower, std_curve_upper = calculate_error_bands(density_data_array)
        plt.plot(np.power(10, Xpoints_tot[k]), median_curve, label='Median Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), linear_mean_curve, label='Linear Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), log_mean_curve, label='Log Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_lower, label='1-sigma Std', color='red', linestyle="dashed")
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_upper, label='1-sigma Std', color='red', linestyle="dashed")
        plt.xlabel(r"log$_{10}$ r [Mpc]", fontsize=17)
        plt.ylabel("log$_{10}$ $\\rho_{\mathrm{gas}}$ [$M_{\odot}$ kpc$^{-3}$]", fontsize=17)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=13)
        plt.savefig(f"Gas_Density_Box_{box_size} {formatted_key}.png", bbox_inches="tight", dpi=400)
        plt.close()
        plt.figure(figsize=(8, 6))
        plt.title(f'DM Density Profile - Data {i + 1} - Mass Range ${formatted_key}$')
        density_data_list = []
        for j in Halo_Information[i][mass_range_key].keys():
            normalized_r = np.power(10, Xpoints_tot[k]) / halo_content[i]["HaloRV"][j]
            sphrho = all_profiles[i][mass_range_key][j]["dmrho"]
            profile_rho = sphrho/(1000)**3
            density_data_list.append(profile_rho)

            plt.plot(np.power(10, Xpoints_tot[k]), profile_rho, alpha = 0.1, color = 'k',  linewidth=0.5)
            plt.xscale("log")
            plt.yscale("log")
        density_data_array = np.array(density_data_list)
        density_data_array_logc = np.copy(density_data_array)
        median_curve = np.median(density_data_array, axis=0)
        linear_mean_curve = np.mean(density_data_array, axis=0)
        log_mean_curve = log_mean_without_zeros(density_data_array_logc)
        std_curve_lower, std_curve_upper = calculate_error_bands(density_data_array)
        plt.plot(np.power(10, Xpoints_tot[k]), median_curve, label='Median Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), linear_mean_curve, label='Linear Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), log_mean_curve, label='Log Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_lower, label='1-sigma Std', color='red', linestyle="dashed")
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_upper, label='1-sigma Std', color='red', linestyle="dashed")
        plt.xlabel(r"log$_{10}$ r [Mpc]", fontsize=17)
        plt.ylabel("log$_{10}$ $\\rho_{\mathrm{DM}}$ [$M_{\odot}$ kpc$^{-3}$]", fontsize=17)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=13)
        plt.savefig(f"DM_Density_Box_{box_size} {formatted_key}.png", bbox_inches="tight", dpi=400)
        
        ##########Star
        plt.figure(figsize=(8, 6))
        plt.title(f'star Density Profile - Data {i + 1} - Mass Range ${formatted_key}$')
        density_data_list = []
        for j in Halo_Information[i][mass_range_key].keys():
            normalized_r = np.power(10, Xpoints_tot[k]) / halo_content[i]["HaloRV"][j]
            sphrho = all_profiles[i][mass_range_key][j]["starrho"]
            profile_rho = sphrho/(1000)**3
            density_data_list.append(profile_rho)

            plt.plot(np.power(10, Xpoints_tot[k]), profile_rho, alpha = 0.1, color = 'k',  linewidth=0.5)
            plt.xscale("log")
            plt.yscale("log")
        density_data_array = np.array(density_data_list)
        density_data_array_logc = density_data_array.copy()
        median_curve = np.median(density_data_array, axis=0)
        linear_mean_curve = np.mean(density_data_array, axis=0)
        log_mean_curve = log_mean_without_zeros(density_data_array_logc)
        std_curve_lower, std_curve_upper = calculate_error_bands(density_data_array)
        plt.plot(np.power(10, Xpoints_tot[k]), median_curve, label='Median Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), linear_mean_curve, label='Linear Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), log_mean_curve, label='Log Mean Curve')
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_lower, label='1-sigma Std', color='red', linestyle="dashed")
        plt.plot(np.power(10, Xpoints_tot[k]), std_curve_upper, label='1-sigma Std', color='red', linestyle="dashed")
        plt.xlabel(r"log$_{10}$ r [Mpc]", fontsize=17)
        plt.ylabel("log$_{10}$ $\\rho_{\mathrm{star}}$ [$M_{\odot}$ kpc$^{-3}$]", fontsize=17)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.legend(fontsize=13)
        plt.savefig(f"Star_Density_Box_{box_size} {formatted_key}.png", bbox_inches="tight", dpi=400)
        plt.close()
    print(f"Finsh the plotting part 1 for Box_{Boxsize[i]}")
    print(f"Halo_info_path: {Halo_info_path}")
    sys.stdout.flush()



    # 存储整体的 all_profiles
overall_halo_profiles_path = os.path.join(directory_path, f'haloinfo_overall_{Boxsize[0]}.h5')
if os.path.exists(overall_halo_profiles_path):
    os.remove(overall_all_profiles_path)
overall_halo_profiles_path = {str(i): all_profiles[i] for i in range(total_snapfiles)}

# 存储整体的 all_profiles
overall_all_profiles_path = os.path.join(directory_path, f'all_profiles_overall_{Boxsize[0]}.h5')
if os.path.exists(overall_all_profiles_path):
    os.remove(overall_all_profiles_path)
overall_all_profiles = {str(i): all_profiles[i] for i in range(total_snapfiles)}

with h5py.File(overall_halo_profiles_path, 'w') as f:
    for key, value in Halo_Information.items():
        group = f.create_group(str(key))
        for sub_key, sub_value in value.items():
            if isinstance(sub_value, (list,  tuple, np.ndarray)):
                group.create_dataset(str(sub_key), data=sub_value)
            elif isinstance(sub_value, dict):
                sub_group = group.create_group(str(sub_key))
                for sub_sub_key, sub_sub_value in sub_value.items():
                    if isinstance(sub_sub_value, (list, tuple, np.ndarray)):
                        sub_group.create_dataset(str(sub_sub_key), data=sub_sub_value)
                    elif isinstance(sub_value, dict):
                        sub_sub_group = sub_group.create_group(str(sub_sub_key))
                        for sub_sub_sub_key, sub_sub_sub_value in sub_sub_value.items():
                            if isinstance(sub_sub_sub_value, (list, tuple, np.ndarray)):
                                if sub_sub_sub_key in sub_sub_group:
                                    del  sub_sub_group[sub_sub_sub_key]
                                sub_sub_group.create_dataset(str(sub_sub_sub_key), data=sub_sub_sub_value)
                            else:
                                sub_sub_group.attrs[str(sub_sub_sub_key)] = sub_sub_sub_value
                    else:
                        sub_group.attrs[str(sub_sub_key)] = sub_sub_value
            else:
                group.attrs[str(sub_key)] = sub_value

print("Data storing part for Halo informaiton")
sys.stdout.flush()

with h5py.File(overall_all_profiles_path, 'w') as f:
    for key, value in overall_all_profiles.items():
        group = f.create_group(str(key))
        for sub_key, sub_value in value.items():
            if isinstance(sub_value, (list, tuple, np.ndarray)):
                group.create_dataset(str(sub_key), data=sub_value)
            elif isinstance(sub_value, dict):
                sub_group = group.create_group(str(sub_key))
                for sub_sub_key, sub_sub_value in sub_value.items():
                    if isinstance(sub_sub_value, (list, tuple, np.ndarray)):
                        sub_group.create_dataset(str(sub_sub_key), data=sub_sub_value)
                    elif isinstance(sub_sub_value, dict):
                        sub_sub_group = sub_group.create_group(str(sub_sub_key))
                        for sub_sub_sub_key, sub_sub_sub_value in sub_sub_value.items():
                            if sub_sub_sub_key in sub_sub_group:
                                del sub_sub_group[sub_sub_sub_key]
                            if isinstance(sub_sub_sub_value, (list, tuple, np.ndarray)):
                                sub_sub_group.create_dataset(str(sub_sub_sub_key), data=sub_sub_sub_value)
                            else:
                                sub_sub_group.attrs[str(sub_sub_sub_key)] = sub_sub_sub_value
                    else:
                        sub_group.attrs[str(sub_sub_key)] = sub_sub_value
            else:
                group.attrs[str(sub_key)] = sub_value

print("Data storing part for overall profiles")
sys.stdout.flush()



# 设定颜色和线条样式的列表，确保这些列表足够长，能表示所有数据集
Xbins_log = np.logspace(-2, 1, num=4)
# 计算每一份的大小
interval_sizes = np.diff(Xbins_log)
# 创建一个新的数组来存储均等分成5个bin的结果
Xbins_log_extended = []
Xbins_tot = []
Xpoints_tot = []
for mass_range_key, selected_indices_range in selected_indices_dict[i].items():
# 对于每一份，将其分成5个均等的log bin
    if len(selected_indices_range) != 0: 
        for kk in range(len(Xbins_log) - 1):
            start_value = Xbins_log[kk]
            end_value = Xbins_log[kk + 1]
            interval_size = interval_sizes[kk]

            # 使用np.logspace来创建均等的log bin
            sub_bins = np.linspace(start_value, start_value + interval_size, num=10)
            Xbins_log_extended.extend(sub_bins[:-1])
        Xbins = np.log10(np.array(Xbins_log_extended[0:20]))
        Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2
        Xbins_tot.append(Xbins)
        Xpoints_tot.append(Xpoints)
    else:
        Xbins = []
        Xpoints = []


vshell = 4/3 * np.pi * (np.power(10, Xbins_tot[0]))**3
vshell = (np.roll(vshell, -1) - vshell)[0:-1]


colors = {
    '3.16e+10-3.16e+11': 'b',
    '3.16e+11-3.16e+12': 'g',
    '3.16e+12-3.16e+13': 'r',
    '3.16e+13-3.16e+14': 'c',
    '3.16e+14-3.16e+15': 'm',
    '3.16e+15-3.16e+16': 'y'
}

linestyles = ['-', '--', '-.', ':']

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
# 设定颜色和线条样式的列表，确保这些列表足够长，能表示所有数据集

def extract_box_size_labels(filename):
    labels = []
    Box_size = []
    Feedback_info = []
    parts = filename.split('_')
    box_size = parts[1]
    Box_size.append(box_size)
    feedback_info = parts[3].split('.')[0] if len(parts) > 3 else "noAGN"
    Feedback_info.append(feedback_info)
    label = f"{box_size} Mpc ({feedback_info})"
    labels.append(label)      
    return box_size, feedback_info, label

def calculate_error_bands(data):
    data[data == 0] = np.nan
    log_data = np.log(data)
    percentiles = [16, 84]
    percentile_values = np.nanpercentile(log_data, percentiles, axis=0)
    lower_bound_curve = percentile_values[0]
    upper_bound_curve = percentile_values[1]
    return np.exp(lower_bound_curve), np.exp(upper_bound_curve)

def format_mass_range(mass_range_key):
    # 分割mass_range_key到两部分
    parts = mass_range_key.split('-')
    
    # 将每部分转换为科学计数法并取对数，然后构造LaTeX格式的字符串
    formatted_parts = [r'10^{' + f"{round(math.log10(float(part)),1)}" + '}' for part in parts]
    
    # 将转换后的部分再次组合
    return '-'.join(formatted_parts)

def plot_profiles(all_profiles, dtype, ylabel, with_error=True):
    plt.figure(figsize=(12, 8))
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]", fontsize=17)
    plt.ylabel(ylabel, fontsize=17)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    
    for i, profiles in enumerate(all_profiles):
        for k, mass_range_key in enumerate(all_profiles[profiles].keys()):
            formatted_key = format_mass_range(mass_range_key)
            density_data_list = []
            for j in Halo_Information[i][mass_range_key].keys():
                data = all_profiles[profiles][mass_range_key][j]
                if dtype == "ne":
                    sphrho = data["sphrho"]
                    density = Mu_e * sphrho / (mH * Mu_H) * MsunTog / (MpcTocm)**3
                elif dtype == "rho_gas":
                    density = np.array(data["sphrho"])/(1000)**3  # For gas
                elif dtype == "rho_dm":
                    density = np.array(data["dmrho"])/(1000)**3  # For dark matter
                elif dtype == "rho_star":
                    density = np.array(data["starrho"])/(1000)**3  # For stars
                density_data_list.append(density)
            density_data_array = np.array(density_data_list)
            log_mean_curve = log_mean_without_zeros(density_data_array)
            if with_error:
                std_curve_lower, std_curve_upper = calculate_error_bands(density_data_array)
                plt.fill_between(np.power(10, Xpoints_tot[k]), std_curve_lower, std_curve_upper, color=colors.get(mass_range_key, 'k'), alpha=0.3)
            plt.plot(np.power(10, Xpoints_tot[k]), log_mean_curve, label=f'{Boxsize_Labels[i]} ${formatted_key} \Odot$', color=colors.get(mass_range_key, 'k'), linestyle=linestyles[i % len(linestyles)])
    
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, labels, fontsize=13, loc='center left', bbox_to_anchor=(1, 0.5))
    plt.savefig(f"Combined_{dtype}_{'Error' if with_error else 'NoError'}_Median_Curves.png", bbox_inches="tight", dpi=400)
    plt.show()

# Example usage with error bands
plot_profiles(all_profiles, "ne", r"log$_{10} n_e$ [cm$^{-3}$]", with_error=True)
plot_profiles(all_profiles, "rho_gas", r"log$_{10}$ $\rho_{\mathrm{gas}}$ [$M_{\odot}$ kpc$^{-3}$]", with_error=True)
plot_profiles(all_profiles, "rho_dm", r"log$_{10}$ $\rho_{\mathrm{DM}}$ [$M_{\odot}$ kpc$^{-3}$]", with_error=True)
plot_profiles(all_profiles, "rho_star", r"log$_{10}$ $\rho_{\mathrm{star}}$ [$M_{\odot}$ kpc$^{-3}$]", with_error=True)

# Example usage without error bands
plot_profiles(all_profiles, "ne", r"log$_{10} n_e$ [cm$^{-3}$]", with_error=False)
plot_profiles(all_profiles, "rho_gas", r"log$_{10}$ $\rho_{\mathrm{gas}}$ [$M_{\odot}$ kpc$^{-3}$]", with_error=False)
plot_profiles(all_profiles, "rho_dm", r"log$_{10}$ $\rho_{\mathrm{DM}}$ [$M_{\odot}$ kpc$^{-3}$]", with_error=False)
plot_profiles(all_profiles, "rho_star", r"log$_{10}$ $\rho_{\mathrm{star}}$ [$M_{\odot}$ kpc$^{-3}$]", with_error=False)


plt.close('all')

print("Finsh the plotting part 2")
sys.stdout.flush()

