#######
import numpy as np
import h5py
import matplotlib.pyplot as plt
import glob
import os
import joblib
from joblib import Parallel, delayed 
from scipy.spatial import cKDTree
import time
import sys
from tqdm import tqdm
import re
from tqdm_joblib import tqdm_joblib
import logging
# 设置日志记录器
logging.basicConfig(
    level=logging.INFO,  # 日志级别
    format="%(asctime)s [%(levelname)s] %(message)s",  # 日志格式
    handlers=[
        logging.StreamHandler(),  # 输出到控制台
        logging.FileHandler("process.log", mode="w")  # 输出到文件
    ]
)
logger = logging.getLogger(__name__)  # 获取记录器
tqdm(disable=False, dynamic_ncols=True, ascii=True)
# 字体设置
font_label = {
    'family': 'serif',
    'size': 20
}
tick_size = 18
font_legend = {
    'family': 'serif',
    'size': 16
}

# 基础路径
#snapshots = [
#    "snapdir_015/snapshot_015", "groups_015/fof_subhalo_tab_015",
#    "snapdir_016/snapshot_016", "groups_016/fof_subhalo_tab_016",
#    "snapdir_017/snapshot_017", "groups_017/fof_subhalo_tab_017",
#    "snapdir_018/snapshot_018", "groups_018/fof_subhalo_tab_018",
#    "snapdir_019/snapshot_019", "groups_019/fof_subhalo_tab_019",
#    "snapdir_020/snapshot_020", "groups_020/fof_subhalo_tab_020"
#]



# 基础路径
base_path_noAGN = "/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/"
base_path_fiducial = "/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/"
storage_path = "f_IGM_results"
if not os.path.exists(storage_path):
    # 创建目录
    os.makedirs(storage_path)
# 函数：检测目录下的 snapdir 和 groups 子目录，并生成 snapshot 列表
def get_snapshots(base_path):
    snapshots = []
    # 获取目录中所有以 snapdir_ 和 groups_ 开头的子目录
    snapdirs = [d for d in os.listdir(base_path) if d.startswith("snapdir_")]
    groupdirs = [d for d in os.listdir(base_path) if d.startswith("groups_")]

    # 确保按编号排序，适配零填充格式
    snapdirs = sorted(snapdirs, key=lambda x: int(re.search(r'\d+', x).group()))
    groupdirs = sorted(groupdirs, key=lambda x: int(re.search(r'\d+', x).group()))

    # 确保 snapdir 和 group 子目录对应
    for snapdir, groupdir in zip(snapdirs, groupdirs):
        snap_num = "{:03d}".format(int(re.search(r'\d+', snapdir).group()))  # 补零到 3 位
        if snap_num == "{:03d}".format(int(re.search(r'\d+', groupdir).group())):  # 编号匹配
            snapshots.append("{}/snapshot_{}".format(snapdir, snap_num))
            snapshots.append("{}/fof_subhalo_tab_{}".format(groupdir, snap_num))
        else:
            print("Warning: Mismatch between {} and {}".format(snapdir, groupdir))

    return snapshots

# 获取两个路径下的 snapshots 列表
snapshots_noAGN = get_snapshots(base_path_noAGN)
snapshots_fiducial = get_snapshots(base_path_fiducial)

# 打印结果
print("Snapshots for noAGN:")
print(snapshots_noAGN)
print("\nSnapshots for fiducial:")
print(snapshots_fiducial)
# 定义缩放因子
alias_snap = {
    "rho": "PartType0/Density",
    "u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates",
    "dmpos": "PartType1/Coordinates",
    "starpos": "PartType4/Coordinates",
    "bhpos": "PartType5/Coordinates",
    "smoothlen": "PartType0/SmoothingLength"
}
alias_fof = {
    "halomass": "Group/GroupMass",
    "halopos": "Group/GroupPos",
    "halonum": "Group/GroupNsubs",
    "halo0": "Group/GroupFirstSub",
    "halolen": "Group/GroupLen",
    "haloRV" : "Group/Group_R_Crit200",
    "haloMV": "Group/Group_M_Crit200",
    "Groupmasstype": "Group/GroupMassType"
   # "GroupID": "IDs"
}

alias_mass = {
    "sphmass": 0,  # 对应粒子类型 0（气体）的质量
    "dmmass": 1,   # 对应粒子类型 1（暗物质）的质量
    "starmass": 4,  # 对应粒子类型 4（恒星）的质量
    "bhmass": 5    # 对应粒子类型 5（黑洞）的质量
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
    "starID": "0"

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
    "starID": "0"

}


        
# 函数：加载分块文件的数据，应用标度因子

def get_scaling_factors(dataset_name, a_scaling, h_scaling):
    """
    获取指定数据集的 a_scaling 和 h_scaling 值。
    """
    if dataset_name in a_scaling and dataset_name in h_scaling:
        return float(a_scaling[dataset_name]), float(h_scaling[dataset_name])
    else:
        raise ValueError(f"Scaling factors for dataset '{dataset_name}' not found.")

# 函数：加载分块文件的数据，应用标度因子
def load_snapshot_data(file_pattern, dataset_name, a, h):
    """
    无分块加载粒子数据，并动态应用标度因子。
    
    参数：
    - file_pattern: 文件路径模式，例如 "snapdir/snapshot"
    - dataset_name: 数据集名称，例如 "sphpos" 或 "halopos"
    - a: 当前快照的尺度因子
    - h: 哈勃常数
    
    返回：
    - numpy 数组，包含加载后的数据
    """
    # 获取数据集的路径和标度因子
    if dataset_name in alias_snap:
        dataset_path = alias_snap[dataset_name]
    elif dataset_name in alias_fof:
        dataset_path = alias_fof[dataset_name]
    elif dataset_name in alias_mass:
        dataset_path = f"PartType{alias_mass[dataset_name]}/Masses"
    else:
        raise ValueError(f"Dataset '{dataset_name}' not found in aliases.")
    
    a_scaling_factor, h_scaling_factor = get_scaling_factors(dataset_name, a_scaling, h_scaling)

    # 加载数据文件
    file_list = sorted(glob.glob(f"{file_pattern}.*.hdf5"))
    if not file_list:
        file_list = [f"{file_pattern}.hdf5"]

    print(f"Loading files for pattern: {file_pattern}, dataset: {dataset_path}")

    data = []
    for file in file_list:
        try:
            with h5py.File(file, "r") as f:
                dataset = f[dataset_path][:]
                #print(f"Dataset {dataset_path} size: {dataset.shape}")
                #sys.stdout.flush()
                # 应用标度因子
                dataset = dataset * (a ** a_scaling_factor) * (h ** h_scaling_factor)
                data.append(dataset)
        except KeyError:
            print(f"Dataset {dataset_path} not found in file {file}. Skipping.")
            continue
        except OSError:
            print(f"Unable to open file {file}. Skipping.")
            continue

    if data:
        return np.concatenate(data, axis=0)
    else:
        raise ValueError(f"No valid files found for dataset: {dataset_name}")

        
############Chunked
def load_snapshot_data_chunk(file_pattern, dataset_name, a, h, chunk_size=2000000):
    """
    分块加载粒子数据，并动态应用标度因子。
    
    参数：
    - file_pattern: 文件路径模式，例如 "snapdir/snapshot"
    - dataset_name: 数据集名称，例如 "sphpos" 或 "halopos"
    - a: 当前快照的尺度因子
    - h: 哈勃常数
    - chunk_size: 分块大小，默认为 1,000,000
    
    返回：
    - numpy 数组，包含加载后的数据
    """
    # 获取数据集的路径和标度因子
    if dataset_name in alias_snap:
        dataset_path = alias_snap[dataset_name]
    elif dataset_name in alias_fof:
        dataset_path = alias_fof[dataset_name]
    elif dataset_name in alias_mass:
        dataset_path = f"PartType{alias_mass[dataset_name]}/Masses"
    else:
        raise ValueError(f"Dataset '{dataset_name}' not found in aliases.")
    
    a_scaling_factor, h_scaling_factor = get_scaling_factors(dataset_name, a_scaling, h_scaling)

    # 加载数据文件
    file_list = sorted(glob.glob(f"{file_pattern}.*.hdf5"))
    if not file_list:
        file_list = [f"{file_pattern}.hdf5"]

    print(f"Loading files for pattern: {file_pattern}, dataset: {dataset_path}")

    data = []
    for file in file_list:
        try:
            with h5py.File(file, "r") as f:
                dataset = f[dataset_path]
                total_size = dataset.shape[0]
                #print(f"Dataset {dataset_path} total size: {total_size}")

                # 分块加载
                for start in range(0, total_size, chunk_size):
                    end = min(start + chunk_size, total_size)
                    chunk = dataset[start:end]

                    # 应用标度因子
                    chunk = chunk * (a ** a_scaling_factor) * (h ** h_scaling_factor)
                    data.append(chunk)
        except KeyError:
            print(f"Dataset {dataset_path} not found in file {file}. Skipping.")
            continue
        except OSError:
            print(f"Unable to open file {file}. Skipping.")
            continue

    if data:
        return np.concatenate(data, axis=0)
    else:
        raise ValueError(f"No valid files found for dataset: {dataset_name}")



        
def load_single_file(file, dataset_path, a_scaling_factor, h_scaling_factor, a, h):
    """
    加载单个文件的数据并应用标度因子。

    参数：
    - file: 单个文件路径
    - dataset_path: 数据集路径
    - a_scaling_factor: a 标度因子
    - h_scaling_factor: h 标度因子
    - a: 当前快照的尺度因子
    - h: 哈勃常数

    返回：
    - numpy 数组，包含加载后的数据，或 None 如果加载失败
    """
    try:
        with h5py.File(file, "r") as f:
            dataset = f[dataset_path][:]
            total_size = dataset.shape[0]
            dataset = dataset * (a ** a_scaling_factor) * (h ** h_scaling_factor)
            return dataset
    except KeyError:
        print(f"Dataset {dataset_path} not found in file {file}.")
    except OSError:
        print(f"Unable to open file {file}.")
    except Exception as e:
        print(f"Error loading {file}: {e}")
    return None

def parallel_load_snapshot(file_pattern, dataset_name, a, h, num_jobs=-1):
    """
    并行加载粒子数据，并动态应用标度因子。

    参数：
    - file_pattern: 文件路径模式，例如 "snapdir/snapshot"
    - dataset_name: 数据集名称，例如 "sphpos" 或 "halopos"
    - a: 当前快照的尺度因子
    - h: 哈勃常数
    - num_jobs: 并行线程数量，默认值为 4

    返回：
    - numpy 数组，包含加载后的数据
    """
    # 获取数据集的路径和标度因子
    if dataset_name in alias_snap:
        dataset_path = alias_snap[dataset_name]
    elif dataset_name in alias_fof:
        dataset_path = alias_fof[dataset_name]
    elif dataset_name in alias_mass:
        dataset_path = f"PartType{alias_mass[dataset_name]}/Masses"
    else:
        raise ValueError(f"Dataset '{dataset_name}' not found in aliases.")
    
    a_scaling_factor, h_scaling_factor = get_scaling_factors(dataset_name, a_scaling, h_scaling)

    # 获取文件列表
    file_list = sorted(glob.glob(f"{file_pattern}.*.hdf5"))
    if not file_list:
        file_list = [f"{file_pattern}.hdf5"]

    print(f"Parallel loading files for pattern: {file_pattern}, dataset: {dataset_path}")

    # 并行加载
    with tqdm_joblib(tqdm(desc=f"Processing loading {file_pattern}", total = len(file_list))) as progress_bar:
        results = Parallel(n_jobs=num_jobs)(
            delayed(load_single_file)(file, dataset_path, a_scaling_factor, h_scaling_factor, a, h)
            for file in file_list
        )

    # 过滤掉 None 的结果并合并
    results = [r for r in results if r is not None]
    return np.concatenate(results, axis=0) if results else np.array([], dtype=np.float32)

        
# 函数：计算 R200 和 M200
def calculate_R200_with_particles(halo_center, particle_data, rho_crit_Msun_Mpc3):
    """
    计算 Halo 的 R200 和 M200。
    """
    r_min = max(1e-4, 0.01 * r_max) # 初始搜索范围 (单位 Mpc)
    tolerance = 1e-2  # 收敛容差
    max_iterations = 100  # 最大迭代次数

    # 整合所有粒子的位置和质量
    all_positions = np.vstack([particle_data[ptype]["positions"] for ptype in particle_data if particle_data[ptype]["positions"].size > 0])
    all_masses = np.hstack([particle_data[ptype]["masses"] for ptype in particle_data if particle_data[ptype]["positions"].size > 0])

    # 构建 KDTree
    tree = cKDTree(all_positions)

    # 动态调整 r_max
    if len(tree.query_ball_point(halo_center, r_max)) < 10:
        print(f"Halo at {halo_center} is too sparse. Skipping.")
        return None, None

    # 迭代寻找 R200
    for _ in range(max_iterations):
        r_mid = (r_min + r_max) / 2.0

        # 查询 r_mid 范围内的粒子
        indices = tree.query_ball_point(halo_center, r_mid)
        enclosed_mass = np.sum(all_masses[indices])  # 包围质量

        # 计算平均密度
        avg_density = enclosed_mass / ((4 / 3) * np.pi * r_mid**3)
        rho_200 = 200 * rho_crit_Msun_Mpc3
        # 打印调试信息
        #if _ > 5:
        #print(f"Iteration {_}: r_mid={r_mid:.4f}, enclosed_mass={enclosed_mass:.4e}, avg_density={avg_density:.4e}, rho_200={rho_200:.4e}")

        # 判断密度条件
        if np.abs(avg_density - 200 * rho_crit_Msun_Mpc3) < tolerance:
            return r_mid, enclosed_mass
        elif avg_density > 200 * rho_crit_Msun_Mpc3:
            r_max = r_mid
        else:
            r_min = r_mid

    raise ValueError("R200 did not converge within the maximum number of iterations.")

def calculate_R200_with_particles(halo_center, particle_data, rho_crit_Msun_Mpc3, r_max):
    """
    Calculate R200 and M200 for a given halo using an iterative method with minimal memory usage.
    """
    r_min = max(1e-4, 0.01 * r_max)  # Initial search range (Mpc)
    tolerance = 1e-1  # Convergence tolerance
    max_iterations = 100  # Maximum iterations

    def compute_enclosed_mass(radius):
        """
        Calculate the enclosed mass within a given radius.
        Iterates over particle types to reduce memory usage.
        """
        enclosed_mass = 0.0
        for ptype in particle_data:
            positions = particle_data[ptype]["positions"]
            masses = particle_data[ptype]["masses"]

            if positions.size > 0:  # Skip empty datasets
                distances = np.linalg.norm(positions - halo_center, axis=1)
                enclosed_mass += np.sum(masses[distances <= radius])
        return enclosed_mass

    previous_r_mid = None  # For tracking convergence issues

    # Iteratively search for R200
    for _ in range(max_iterations):
        r_mid = (r_min + r_max) / 2.0
        enclosed_mass = compute_enclosed_mass(r_mid)
        avg_density = enclosed_mass / ((4 / 3) * np.pi * r_mid**3)
        rho_200 = 200 * rho_crit_Msun_Mpc3

        # Debugging information
        print(f"Iteration {_}: r_mid={r_mid:.4f}, enclosed_mass={enclosed_mass:.4e}, "
              f"avg_density={avg_density:.4e}, rho_200={rho_200:.4e}")
        
        # Convergence criteria
        if np.abs(avg_density - rho_200) < tolerance:
            return r_mid, enclosed_mass
        elif avg_density > rho_200:
            r_min = r_mid  # Expand the searching area
        else:
            r_max = r_mid  # Shrink the searching area

        # Early exit for extreme cases (handle no progress)
        if r_mid == previous_r_mid:
            print("No progress in R200 convergence, stopping iteration.")
            return None, None
        previous_r_mid = r_mid

    raise ValueError("R200 did not converge within the maximum number of iterations.")



# 函数：提取 R200 范围内的粒子
def get_particles_within_R200(halo_center, R200, particle_data):
    """
    Extract particles within R200 for a given halo.
    Uses KDTree for fast spatial querying.
    """
    result = {}
    for ptype in particle_data:
        positions = particle_data[ptype]["positions"]
        masses = particle_data[ptype]["masses"]

        # Check if KDTree is pre-computed
        if "kdtree" not in particle_data[ptype]:
            particle_data[ptype]["kdtree"] = cKDTree(positions)
        
        kdtree = particle_data[ptype]["kdtree"]
        indices = kdtree.query_ball_point(halo_center, R200)

        result[ptype] = {
            "positions": positions[indices],
            "masses": masses[indices]
        }
    return result


def filter_particles_near_halo(halo_center, particle_data, max_distance=10.0, chunk_size=1000000):
    """
    Filter particles within max_distance from the halo center using chunk processing.
    
    Parameters:
    - halo_center: The position of the halo center.
    - particle_data: A dictionary containing particle positions and masses.
    - max_distance: Maximum distance to filter particles (default 10.0).
    - chunk_size: Number of particles to process in each chunk.
    
    Returns:
    - filtered_data: A dictionary containing filtered positions and masses.
    """
    filtered_data = {}
    for ptype in particle_data:
        positions = particle_data[ptype]["positions"]
        masses = particle_data[ptype]["masses"]
        num_particles = masses.shape[0]
        print(f"num_pariticles for {ptype}: {num_particles}")
        if num_particles > 0:
            filtered_positions = []
            filtered_masses = []
            
            # Process in chunks
            for start in range(0, num_particles, chunk_size):
                end = min(start + chunk_size, num_particles)
                chunk_positions = positions[start:end]
                chunk_masses = masses[start:end]
                
                # Calculate distances for the chunk
                distances = np.linalg.norm(chunk_positions - halo_center, axis=1)
                mask = distances <= max_distance
                
                # Append filtered data
                filtered_positions.append(chunk_positions[mask])
                filtered_masses.append(chunk_masses[mask])
            
            # Concatenate filtered chunks
            if not filtered_positions:
                filtered_data[ptype] = {"positions": np.array([]), "masses": np.array([])}
            else:
                filtered_data[ptype] = {
                    "positions": np.concatenate(filtered_positions, axis=0),
                    "masses": np.concatenate(filtered_masses, axis=0),
                }

    if filtered_data.get("star"):
        print(f"Filtered star positions: {len(filtered_data['star']['positions'])}")
    else:
        print("No star particles passed the filtering criteria.")
    return filtered_data

# 划分空间并构建每个区域的 KDTree
def build_kdtrees_by_region(particle_data, box_size, region_size, chunk_size=1000000):
    """
    构建带有周期边界条件的 KDTree，按空间区域划分，支持分块处理以降低内存使用。
    
    Parameters:
    - particle_data: 包含粒子坐标和质量的数据字典
    - box_size: 模拟盒子的大小 (Mpc)
    - region_size: 划分区域的大小 (Mpc)
    - chunk_size: 每次处理的粒子数量 (默认 1,000,000)
    
    Returns:
    - kdtrees: 分区域的 KDTree 数据
    """
    kdtrees = {}

    for ptype in particle_data:
        num_particles = particle_data[ptype]["positions"].shape[0]
        print(f"Processing particle type: {ptype}, Total particles: {num_particles}")

        # 分块处理粒子数据
        for start in range(0, num_particles, chunk_size):
            end = min(start + chunk_size, num_particles)

            # 加载当前块的粒子位置和质量
            chunk_positions = np.mod(particle_data[ptype]["positions"][start:end], box_size)  # 应用周期边界
            chunk_masses = particle_data[ptype]["masses"][start:end]

            # 根据位置划分粒子到区域
            region_ids = (chunk_positions // region_size).astype(int)
            unique_regions = np.unique(region_ids, axis=0)

            for region_id in unique_regions:
                mask = np.all(region_ids == region_id, axis=1)
                region_positions = chunk_positions[mask]
                region_masses = chunk_masses[mask]
                
                # 构建或更新 KDTree
                region_key = tuple(region_id)
                if region_key not in kdtrees:
                    kdtrees[region_key] = {
                        "positions": [],
                        "masses": [],
                    }
                kdtrees[region_key]["positions"].append(region_positions)
                kdtrees[region_key]["masses"].append(region_masses)

    # 构建最终的 KDTree 数据
    for region_key in kdtrees:
        positions = np.concatenate(kdtrees[region_key]["positions"], axis=0)
        masses = np.concatenate(kdtrees[region_key]["masses"], axis=0)
        kdtrees[region_key] = {
            "kdtree": cKDTree(positions, boxsize=box_size),
            "masses": masses
        }

    return kdtrees


def build_kdtrees_by_region_parallel(particle_data, box_size, region_size, chunk_size=1000000, n_jobs=-1):
    """
    构建带有周期边界条件的 KDTree，按空间区域划分，支持分块和并行处理。
    
    Parameters:
    - particle_data: 包含粒子坐标和质量的数据字典
    - box_size: 模拟盒子的大小 (Mpc)
    - region_size: 划分区域的大小 (Mpc)
    - chunk_size: 每次处理的粒子数量 (默认 1,000,000)
    - n_jobs: 并行进程数，默认为 -1 (使用所有可用核心)
    
    Returns:
    - kdtrees: 分区域的 KDTree 数据
    """
    def process_chunk(start, end, positions, masses):
        """
        处理一个粒子块，划分到空间区域并构建临时 KDTree 数据。
        """
        chunk_positions = np.mod(positions[start:end], box_size)  # 应用周期边界
        chunk_masses = masses[start:end]
        region_ids = (chunk_positions // region_size).astype(int)
        unique_regions = np.unique(region_ids, axis=0)

        local_kdtrees = {}
        for region_id in unique_regions:
            mask = np.all(region_ids == region_id, axis=1)
            region_positions = chunk_positions[mask]
            region_masses = chunk_masses[mask]
            
            region_key = tuple(region_id)
            if region_key not in local_kdtrees:
                local_kdtrees[region_key] = {
                    "positions": [],
                    "masses": [],
                }
            local_kdtrees[region_key]["positions"].append(region_positions)
            local_kdtrees[region_key]["masses"].append(region_masses)

        return local_kdtrees

    # 准备数据并设置进度显示
    kdtrees = {}
    for ptype in particle_data:
        positions = particle_data[ptype]["positions"]
        masses = particle_data[ptype]["masses"]
        num_particles = positions.shape[0]
        print(f"Processing particle type: {ptype}, Total particles: {num_particles}")
        with tqdm_joblib(tqdm(desc=f"Processing {ptype} Chunks", total=num_particles // chunk_size + 1)) as progress_bar:
            # 并行分块处理
            results = Parallel(n_jobs=n_jobs)(
                delayed(process_chunk)(
                    start,
                    min(start + chunk_size, num_particles),
                    positions,
                    masses,
                )
                for start in range(0, num_particles, chunk_size)
            )
        # 合并各进程的结果
        for local_kdtrees in results:
            for region_key, data in local_kdtrees.items():
                if region_key not in kdtrees:
                    kdtrees[region_key] = {
                        "positions": [],
                        "masses": [],
                    }
                kdtrees[region_key]["positions"].extend(data["positions"])
                kdtrees[region_key]["masses"].extend(data["masses"])

    # 构建最终的 KDTree 数据
    for region_key in kdtrees:
        positions = np.concatenate(kdtrees[region_key]["positions"], axis=0)
        masses = np.concatenate(kdtrees[region_key]["masses"], axis=0)
        kdtrees[region_key] = {
            "kdtree": cKDTree(positions, boxsize=box_size),
            "masses": masses
        }

    return kdtrees



# 查询 Halo 的邻近区域
def query_halo_with_regions(halo_center, kdtrees, max_distance, region_size, box_size, ptype):
    """
    查询 Halo 的邻近粒子，按粒子类型区分，并支持周期边界条件。
    
    Parameters:
    - halo_center: Halo 的中心坐标 (Mpc)
    - kdtrees: 按粒子类型和区域组织的 KDTree 数据
    - max_distance: 最大搜索半径 (Mpc)
    - region_size: 划分区域的大小 (Mpc)
    - box_size: 模拟盒子的大小 (Mpc)
    - ptype: 当前粒子类型 (如 'gas', 'dm', 'star', 'bh')
    
    Returns:
    - filtered_positions: 邻近粒子的坐标
    - filtered_masses: 邻近粒子的质量
    """
    halo_center = np.mod(halo_center, box_size)
    region_id = (halo_center // region_size).astype(int)
    neighbor_regions = [
        tuple(np.mod(region_id + offset, box_size // region_size))
        for offset in np.ndindex(3, 3, 3)
    ]

    # Check if particle type exists in kdtrees
    if ptype not in kdtrees:
        logging.warning("Particle type '%s' not found in kdtrees. Returning empty arrays.", ptype)
        return np.array([]), np.array([])

    filtered_positions = []
    filtered_masses = []

    # Iterate over neighboring regions
    for neighbor_region in neighbor_regions:
        if neighbor_region not in kdtrees[ptype]:
            logging.debug("Neighbor region %s not found for particle type '%s'. Skipping.", neighbor_region, ptype)
            continue

        kdtree = kdtrees[ptype][neighbor_region]["kdtree"]
        masses = kdtrees[ptype][neighbor_region]["masses"]

        # Query KDTree for particles within max_distance
        indices = kdtree.query_ball_point(halo_center, max_distance)
        filtered_positions.append(kdtree.data[indices])
        filtered_masses.append(masses[indices])

    # Combine results
    if filtered_positions:
        filtered_positions = np.concatenate(filtered_positions, axis=0)
        filtered_masses = np.concatenate(filtered_masses, axis=0)
    else:
        filtered_positions = np.array([])
        filtered_masses = np.array([])

    return filtered_positions, filtered_masses





def process_halo(halo_idx, halo_center, true_R200, true_M200, kdtrees, particle_types, rho_crit_Msun_Mpc3, region_size, box_size):
    """
    处理单个 Halo，计算 R200 和 gas_mass_within_R200。
    """
    if true_M200 < 0.1:  # Skip low-mass Halos
        logger.info(f"Halo {halo_idx} at {halo_center} has M200={true_M200:.3e}, skipping.")
        return None

    logger.info(f"Processing Halo {halo_idx}: R200={true_R200:.5f}, M200={true_M200:.5f}")

    # 查询邻近区域的粒子，按类型区分
    filtered_particle_data = {}
    for ptype in particle_types:
        filtered_positions, filtered_masses = query_halo_with_regions(
            halo_center, kdtrees, max_distance=5 * true_R200, region_size=region_size, box_size=box_size, ptype=ptype
        )
        if len(filtered_positions) > 0:
            filtered_particle_data[ptype] = {
                "positions": filtered_positions,
                "masses": filtered_masses,
            }

    # 如果没有任何粒子类型的邻近粒子，跳过
    if len(filtered_particle_data) == 0:
        logger.info(f"Halo {halo_idx} has no nearby particles. Skipping.")
        return None

    # 计算 Halo 的 R200 和 M200
    start_time_cal200 = time.time()
    calc_R200, calc_M200 = calculate_R200_with_particles(
        halo_center, filtered_particle_data, rho_crit_Msun_Mpc3, 5 * true_R200
    )
    end_time_cal200 = time.time()
    run_time_cal200 = end_time_cal200 - start_time_cal200
    if halo_idx % 200 == 0:
        logger.info(f"Halo {halo_idx}: calculate time for R_200 in {run_time_cal200:.2f} seconds.")

    # 如果未成功计算 R200，跳过
    if calc_R200 is None:
        logger.info(f"Halo {halo_idx}: R200 calculation failed. Skipping.")
        return None

    # 提取 R200 范围内的粒子
    if halo_idx % 200 == 0:
        start_time_get200 = time.time()
    particles_within_R200 = get_particles_within_R200(halo_center, calc_R200, filtered_particle_data)
    if halo_idx % 200 == 0:    
        end_time_get200 = time.time()
        run_time_get200 = end_time_get200 - start_time_get200
    if halo_idx % 200 == 0:
        logger.info(f"Halo {halo_idx}: get time for R_200 in {run_time_get200:.2f} seconds.")
    
    # 计算气体质量
    gas_mass_within_R200 = np.sum(particles_within_R200["gas"]["masses"])

    # 打印调试信息
    if halo_idx % 200 == 0:
        logger.info(f"Halo {halo_idx}: calc_R200={calc_R200:.4f}, calc_M200={calc_M200:.4e}, gas_mass_within_R200={gas_mass_within_R200:.4e}")

    return gas_mass_within_R200




# 主函数：计算 f_IGM
def calculate_f_IGM_with_regions(base_path, snapshots, output_file, label="f", box_size=100.0, region_size=10.0):
    redshifts = []
    f_IGM_values = []
    
    # 创建一个 HDF5 文件用于存储每个 Halo 的气体质量
    with h5py.File(output_file, "w") as hdf5_file:
        for i in range(0, len(snapshots), 2):
            snapfile = base_path + snapshots[i]
            groupfile = base_path + snapshots[i + 1]
            
            print(f"\nProcessing Snapshot: {snapshots[i]} and {snapshots[i + 1]}")

            # 提取当前的 scale factor a 和 Hubble 参数 h
            try:
                with h5py.File(f"{snapfile}.0.hdf5", "r") as f_snap:
                    a = f_snap["Header"].attrs["Time"]
                    z = 1 / a - 1
                    redshifts.append(z)
                    try:
                        h = f_snap["Header"].attrs["HubbleParam"]
                        Omega_0 = f_snap["Header"].attrs["Omega0"]
                        OmegaLambda = f_snap["Header"].attrs["OmegaLambda"]
                    except:
                        h = f_snap["Parameters"].attrs["HubbleParam"]
                        Omega_0 = f_snap["Parameters"].attrs["Omega0"]
                        OmegaLambda = f_snap["Parameters"].attrs["OmegaLambda"]
            except OSError:
                print(f"Error reading header for {snapfile}. Skipping.")
                continue

            # 计算临界密度
            G = 6.67430e-8  # 引力常数 (cm^3 g^-1 s^-2)
            H0_cgs = (h * 100) * 1e5 / 3.08567758e24  # H0 转为 cgs 单位 (s^-1)
            rho_crit = 3 * H0_cgs**2 / (8 * np.pi * G)
            rho_crit_Msun_Mpc3 = rho_crit * (3.08567758e24)**3 / 1.98847e43  # 转为 1e10 Msun/Mpc^3
            start_time = time.time()
            # 加载粒子数据并应用标度
            try:
                sphmass = parallel_load_snapshot(snapfile, "sphmass", a, h)
                sphpos = parallel_load_snapshot(snapfile, "sphpos", a, h)
                dmpos = parallel_load_snapshot(snapfile, "dmpos", a, h)
                dmmass = parallel_load_snapshot(snapfile, "dmmass", a, h)
                starpos = parallel_load_snapshot(snapfile, "starpos", a, h)
                starmass = parallel_load_snapshot(snapfile, "starmass", a, h)
                bhpos = parallel_load_snapshot(snapfile, "bhpos", a, h) if label == "f" else None
                bhmass = parallel_load_snapshot(snapfile, "bhmass", a, h) if label == "f" else None

                # 输出 sphpos 和 halopos 的最大值
                print(f"Max sphpos: {np.max(sphpos):.4f} Mpc")
                print(f"Min sphpos: {np.min(sphpos):.4f} Mpc")
            except (KeyError, ValueError) as e:
                print(f"Error loading snapshot: {e}")
                continue

            # 加载 Halo 数据并应用标度
            try:
                halopos = load_snapshot_data(groupfile, "halopos", a, h)
                haloRV = load_snapshot_data(groupfile, "haloRV", a, h)
                haloMV = load_snapshot_data(groupfile, "haloMV", a, h)

                # 输出 halopos 的最大值
                print(f"Max halopos: {np.max(halopos):.4f} Mpc")
                print(f"Min halopos: {np.min(halopos):.4f} Mpc")
            except (KeyError, ValueError) as e:
                print(f"Error loading FoF file: {e}")
                continue

            # 物理距离
            box_size_physical = box_size / h * a
            region_size_physical = region_size / h * a
            # 组装粒子数据
            particle_data = {
                "gas": {"positions": sphpos, "masses": sphmass},
                "dm": {"positions": dmpos, "masses": dmmass},
                "star": {"positions": starpos, "masses": starmass},
            }
            if label == "f":
                particle_data["bh"] = {"positions": bhpos, "masses": bhmass}
            # 动态生成粒子种类列表
            particle_types = list(particle_data.keys())

            # 构建分区域 KDTree
            print("Building regional KDTree...")
            kdtrees =  build_kdtrees_by_region_parallel(
                particle_data, 
                box_size=box_size_physical, 
                region_size=region_size_physical, 
                chunk_size=1000000  # 根据内存设置合适的块大小
            )
            print("Regional KDTree built.")

            total_gas_mass = np.sum(sphmass)
            halo_gas_masses = []
            with tqdm_joblib(tqdm(desc = "Processing Halos", total = len(halopos))) as progress_bar:
                halo_gas_masses = Parallel(n_jobs=-1)(
                    delayed(process_halo)(
                        halo_idx, 
                        halo_center, 
                        haloRV[halo_idx], 
                        haloMV[halo_idx], 
                        kdtrees, 
                        particle_types, 
                        rho_crit_Msun_Mpc3, 
                        region_size_physical, 
                        box_size_physical
                    )
                    for halo_idx, halo_center in enumerate(halopos)
                )
            # 过滤掉 None 值
            halo_gas_masses = [mass for mass in halo_gas_masses if mass is not None]

            # 保存每个 Snapshot 的 Halo 气体质量到 HDF5 文件
            hdf5_file.create_dataset(f"snapshot_{snapshots[i]}_gas_mass", data=np.array(halo_gas_masses))

            # 计算 f_IGM
            total_halo_gas_mass = np.sum(halo_gas_masses)
            IGM_mass = total_gas_mass - total_halo_gas_mass
            f_IGM = IGM_mass / total_gas_mass
            f_IGM_values.append(f_IGM)
            print(f"Redshift z={z:.2f}, f_IGM={f_IGM:.4f}")
            end_time = time.time()
            print(f"Calculation {end_time - start_time:.2f} seconds.")
    return redshifts, f_IGM_values
# 计算 noAGN 和 fiducial 的 f_IGM
redshifts_noAGN, f_IGM_noAGN =  calculate_f_IGM_with_regions(base_path_noAGN, snapshots_noAGN[-5:], f"{storage_path}/halo_gas_r200f.hdf5", "f")
redshifts_fiducial, f_IGM_fiducial =  calculate_f_IGM_with_regions(base_path_fiducial, snapshots_fiducial[-5:], f"{storage_path}/halo_gas_r200n.hdf5", "n")

# 绘制 f_IGM 的对比图
plt.figure(figsize=(10, 6))
plt.plot(redshifts_noAGN, f_IGM_noAGN, marker='o', label="noAGN")
plt.plot(redshifts_fiducial, f_IGM_fiducial, marker='s', label="fiducial")
plt.xlabel("Redshift z", fontdict=font_label)
plt.ylabel("$f_{IGM}$", fontdict=font_label)
plt.title("$f_{IGM}$ Evolution with Redshift", fontdict=font_label)
plt.xticks(fontsize=tick_size)
plt.yticks(fontsize=tick_size)
plt.gca().invert_xaxis()  # 红移从高到低
plt.grid()
plt.legend(prop=font_legend)
plt.show()
plt.savefig(f"{storage_path}/f_z_evolution")