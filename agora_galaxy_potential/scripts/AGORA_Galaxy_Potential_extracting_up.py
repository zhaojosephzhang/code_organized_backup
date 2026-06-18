from cProfile import label
import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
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
from scipy.optimize import root_scalar
import glob
from tqdm import tqdm  
import matplotlib
from matplotlib.colors import ListedColormap
font_label = {
    'family': 'serif',
    'size': 25
}

tick_size = 18

font_legend= {
    'family': 'serif',
    'size': 18
}
font_legend_small = {
    'family': 'serif',
    'size': 17
}
directory_path = "/sqfs/work/hp240141/z6b616/sims/cosmoRun/cal4v3/output/"
storage_path = "/sqfs/work/hp240141/z6b340/results/Zoom_in/AGORA/cal4v3/grid_data/"
if not os.path.exists(storage_path):
    os.makedirs(storage_path)
    print(f"Directory {storage_path} created.")
Figure_storage =  os.path.join(storage_path, "figures")
Data_storage =  storage_path 
if not os.path.exists(Figure_storage):
    os.makedirs(Figure_storage)
    print(f"Directory {Figure_storage} created.")
if not os.path.exists(Data_storage):
    os.makedirs(Data_storage)
    print(f"Directory {Data_storage} created.")

def get_zoomin_data(base_path, pattern = "zoom40kpc_"):
    slices = []
    slices = [d for d in os.listdir(base_path) if d.startswith(pattern)]
    slices = sorted(slices, key=lambda x: int(re.search(r'\d+', x.split("_")[1]).group()))
    data_path = []
    for x in slices:
        data_path.append(os.path.join(base_path, x))
    return slices, data_path 
    

def apply_scaling(data, a, h, a_exp, h_exp):
    return data * (a ** a_exp) * (h ** h_exp)

def find_center_by_potential(grid_pos, potential):
    min_idx = np.argmin(potential)
    return grid_pos[min_idx]

def compute_half_mass_radius(density, grid_pos, center, cell_volume):
    distances = np.linalg.norm(grid_pos - center, axis=1)
    masses = density * cell_volume
    sort_idx = np.argsort(distances)
    cumulative_mass = np.cumsum(masses[sort_idx])
    half_mass = cumulative_mass[-1] / 2.0
    half_mass_radius = distances[sort_idx[np.searchsorted(cumulative_mass, half_mass)]]
    return half_mass_radius, cumulative_mass[-1]
    

def load_grid_data(file, Data_prepared, scaling=True):
    results = {}

    with h5py.File(file, "r") as f:
        header = f["Header"]
        parameters = f["Parameters"]
        h = parameters.attrs["HubbleParam"]
        a = header.attrs["Time"]
        z = header.attrs["Redshift"]

        results["a"] = a
        results["h"] = h
        results["z"] = z

        data = {}
        attrs = {}
        for key, name in Data_prepared.items():
            raw = f["Cell"][name][()]
            a_scaling = f["Cell"][name].attrs.get("a_scaling", 1)
            h_scaling = f["Cell"][name].attrs.get("a_scaling", 1.0)
            length_scaling = f["Cell"][name].attrs.get("length_scaling", 1.0)
            mass_scaling = f["Cell"][name].attrs.get("mass_scaling", 1.0)
            velocity_scaling = f["Cell"][name].attrs.get("velocity_scaling", 1.0)
            to_cgs = f["Cell"][name].attrs.get("to_cgs", 1.0)
            data[key] = apply_scaling(raw, a, h, a_scaling, h_scaling) if scaling else raw
            attrs[key] = {
                "a_scaling": a_scaling,
                "h_scaling": h_scaling,
                "length_scaling": length_scaling,
                "mass_scaling": mass_scaling,
                "velocity_scaling": velocity_scaling,
                "to_cgs": to_cgs
            }
        
        grid_pos = data["gridpos"]
        potential = data["Potential"]
        star_velocity = data["StarVelocity"]
        center = find_center_by_potential(grid_pos, potential)
        results["center_position"] = center
        #print(f"center : {center}")
        box = grid_pos.max(axis=0) - grid_pos.min(axis=0)
        resolution = int(round(len(grid_pos) ** (1/3)))
        cell_volume = np.prod(box / resolution)
        results["cell_volume"] = cell_volume

        for rho_key, label in [
            ("rho_DM", "DM"),
            ("rho_gas", "Gas"),
            ("rho_star", "Star")
        ]:
            r_half, m_total = compute_half_mass_radius(data[rho_key], grid_pos, center, cell_volume)
            results[f"R_half_{label}"] = r_half
            results[f"M_total_{label}"] = m_total
            results[f"R_half_{label}_unit"] = "Mpc"
            results[f"M_total_{label}_unit"] = "1e10Msun"

        # Compute average metallicity and total SFR
        if "rho_gas" in data and "Z_gas" in data:
            m_gas = data["rho_gas"] * cell_volume
            Z_gas_avg = np.sum(m_gas * data["Z_gas"]) / np.sum(m_gas)
            results["Z_gas_avg"] = Z_gas_avg
        if "rho_star" in data and "Z_star" in data:
            m_star = data["rho_star"] * cell_volume
            Z_star_avg = np.sum(m_star * data["Z_star"]) / np.sum(m_star)
            results["Z_star_avg"] = Z_star_avg

        if "SFR" in data:
            total_sfr = np.sum(data["SFR"] * cell_volume)
            results["SFR_total"] = total_sfr
        #print("Z_star_avg =", results.get("Z_star_avg", "N/A"))
        #print("Z_gas_avg =", results.get("Z_gas_avg", "N/A"))
        #print("SFR_total =", results.get("SFR_total", "N/A"))

        for key in data:
            results[key] = data[key]
            results[f"{key}_attrs"] = attrs.get(key, {})
    #print(data.keys())
    return results

def save_to_hdf5(results, Data_saved, output_file, scaling= True):
    with h5py.File(output_file, "w") as f:
        header = f.create_group("Header")
        header.attrs["a"] = results["a"]
        header.attrs["h"] = results["h"]
        header.attrs["z"] = results["z"]
        header.attrs["center_position"] = results["center_position"]
        header.attrs["cell_volume"] = results["cell_volume"]

        derived = f.create_group("Derived")
        for key in ["R_half_DM", "R_half_Gas", "R_half_Star"]:
            derived.attrs[key] = results[key]
            derived.attrs[f"{key}_unit"] = "Mpc"
        for key in ["M_total_DM", "M_total_Gas", "M_total_Star"]:
            derived.attrs[key] = results[key]
            derived.attrs[f"{key}_unit"] = "1e10Msun"
        # ✅ 加上平均金属丰度和总SFR
        if "Z_star" in results:
            derived.attrs["Z_star_avg"] = results["Z_star_avg"]
        if "Z_gas" in results:
            derived.attrs["Z_ga_avgs"] = results["Z_gas_avg"]
        if "SFR_total" in results:
            derived.attrs["SFR_total"] = results["SFR_total"]
            derived.attrs["SFR_total_unit"] = "Msun/yr"
        cell_group = f.create_group("Cell")
        for key in Data_saved:
            #if key.startswith("rho_") or key.startswith("Z_") or key.startswith("SFR"):
                #continue
            dataset = cell_group.create_dataset(key, data=results[key])
            unit_note = 'scaled physical unit (with a^a_scaling * h^h_scaling)' if scaling else 'raw code unit'
            dataset.attrs['ApplyScaling'] = unit_note
            # 存储属性
            for attr_name, attr_val in results.get(f"{key}_attrs", {}).items():
                dataset.attrs[attr_name] = attr_val              

def project_2d(data_3d, grid_pos, axis=2, resolution=256, weight=None):

    coords = grid_pos[:, [i for i in range(3) if i != axis]]
    data_flat = data_3d.flatten()

    coord_min = coords.min(axis=0)
    coord_max = coords.max(axis=0)
    norm_coords = (coords - coord_min) / (coord_max - coord_min + 1e-10)  # 防止除以0
    #print(f"norm_coords_len :{len(norm_coords)}")
    pix_coords = np.floor(norm_coords * resolution).astype(int)
    pix_coords = np.clip(pix_coords, 0, resolution - 1)
    
    # 判断是否为 (N,3) 的矢量输入
    is_vector = (np.ndim(data_3d) == 2 and data_3d.shape[1] == 3)
    N = pix_coords.shape[0]
    if weight is None:
        weight_flat = np.ones(N, dtype=float)
    else:
        w = np.asarray(weight).reshape(-1)
        assert w.shape[0] == N, "weight 的长度必须与粒子数一致"
        weight_flat = w.astype(float)
    #print(f"pix_coords_len :{len(pix_coords)}")
    image = np.zeros((resolution, resolution))
    weight_sum = np.zeros((resolution, resolution))
    #print(image.shape)
    if not is_vector:
        # -------- 标量分箱（与你原来一致）--------
        data_flat = np.asarray(data_3d).reshape(-1)
        assert data_flat.shape[0] == N, "标量数据长度必须与粒子数一致"
        image = np.zeros((resolution, resolution), dtype=float)
        weight_sum = np.zeros((resolution, resolution), dtype=float)
        for i in range(len(data_flat)):
            x, y = pix_coords[i]
            w = weight_flat[i] if weight is not None else 1.0
            image[x, y] += data_flat[i] * w
            weight_sum[x, y] += w

        image = np.divide(image, weight_sum, out=np.zeros_like(image), where=(weight_sum != 0))
    else:
        vec = np.asarray(data_3d, dtype=float)
        assert vec.shape[0] == N and vec.shape[1] == 3, "矢量输入需为 (N,3)"
        image_vec = np.zeros((resolution, resolution, 3), dtype=float)
        weight_sum = np.zeros((resolution, resolution), dtype=float)
        for i in range(N):
            x, y = pix_coords[i]
            w = weight_flat[i]
            # 三个分量分别累计（与标量相同的加权方式）
            image_vec[x, y, 0] += vec[i, 0] * w
            image_vec[x, y, 1] += vec[i, 1] * w
            image_vec[x, y, 2] += vec[i, 2] * w
            weight_sum[x, y] += w

        for k in range(3):
            image_vec[..., k] = np.divide(
                image_vec[..., k], weight_sum,
                out=np.zeros_like(weight_sum),
                where=(weight_sum != 0)
            )
        return image_vec
    return image


def plot_projection(data, grid_pos, axis, title, save_path, weight=None, z=None, h = 0.702):
    def robust_lognorm(arr, p_lo=5, p_hi=99.5, floor=1e-12):
        finite = np.isfinite(arr)
        pos = arr[finite & (arr > 0)]
        if pos.size == 0:
            return matplotlib.colors.LogNorm(vmin=floor, vmax=floor*10)
        vmin = max(np.nanpercentile(pos, p_lo), floor)
        vmax = np.nanpercentile(pos, p_hi)
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin * 10.0
        return matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
    def dm_cmap_truncated():
        # 近似“蓝/灰/红”的宇宙网观感；截掉最亮端避免过曝
        base = plt.cm.get_cmap('coolwarm')    # 蓝↔红的骨架
        # 取 0.06–0.92 区间，压掉最暗的黑和最亮的白
        return ListedColormap(base(np.linspace(0.06, 0.99, 256)))
        
    proj = project_2d(data, grid_pos, axis, weight=weight)
    ax1, ax2 = [i for i in range(3) if i != axis]
    extent = [
        grid_pos[:, ax1].min(), grid_pos[:, ax1].max(),
        grid_pos[:, ax2].min(), grid_pos[:, ax2].max()
    ]
    xmin, xmax, ymin, ymax = extent
    H = W = proj.shape[0] if proj.ndim == 2 else proj.shape[0]  # resolution
    dx = (xmax - xmin) / W
    dy = (ymax - ymin) / H

    plt.figure(figsize=(5,5))
        
    #if title.lower().startswith("potential"):
        # 不再强制取负号或屏蔽正值
        # 保留势能的正负号信息，直接根据范围确定色标
     #   vmin = np.nanmin(proj)
      #  vmax = np.nanmax(proj)
        #print(f"v_min: {vmin}")
        #print(f"v_max: {vmax}")

       # if vmin < 0 and vmax > 0:
            # --- 情况1：既有正又有负，用双向色图 ---
        #    norm = matplotlib.colors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
         #   cmap = 'RdBu_r'
          #  cbar_label = r"$\Phi\ [{\rm (km/s)^2}]$"
        #elif vmax <= 0:
            # --- 情况2：全为负值，画 -Φ ---
        #    proj = -proj
        #    vmin, vmax = np.nanmin(proj), np.nanmax(proj)
        #    norm = matplotlib.colors.LogNorm(vmin=max(vmin, 1e-10), vmax=vmax)
        #    cmap = 'viridis'
        #    cbar_label = r"$-\Phi\ [{\rm (km/s)^2}]$"
        #else:
            # --- 情况3：全为正值，直接画 Φ ---
        #    norm = matplotlib.colors.LogNorm(vmin=max(vmin, 1e-10), vmax=vmax)
        #    cmap = 'magma'
        #    cbar_label = r"$\Phi\ [{\rm (km/s)^2}]$"

        #plt.imshow(proj.T, origin='lower', extent=extent, cmap=cmap, norm=norm)
        #plt.title(title)
        #cbar = plt.colorbar()
        #cbar.set_label(cbar_label)
    if title.lower().startswith("potential"):
        vmin = np.nanmin(proj)
        vmax = np.nanmax(proj)
        cmap = 'RdBu_r'  # 红=高势区，蓝=深势阱
        label = r"$\Phi\ [{\rm (km/s)^2}]$"

        if vmax <= 0:
            # 全负：势阱，只显示 -Φ（对数色标）
            proj = -proj  # 变成正数以便 LogNorm 显示
            vmin_p = np.nanpercentile(proj, 1)
            vmax_p = np.nanpercentile(proj, 99.5)
            norm = matplotlib.colors.LogNorm(vmin=max(vmin_p, 1e-10), vmax=vmax_p)
            cmap = plt.cm.get_cmap('RdBu_r')
            # 把色图只取前半段（蓝→白），表示负势区
            colors = cmap(np.linspace(0.0, 0.5, 256))
            cmap = matplotlib.colors.ListedColormap(colors)
            label = r"$-\Phi\ [{\rm (km/s)^2}]$"

        elif vmin >= 0:
            # 全正：高势区，只显示 Φ（对数色标）
            vmin_p = np.nanpercentile(proj, 1)
            vmax_p = np.nanpercentile(proj, 99.5)
            norm = matplotlib.colors.LogNorm(vmin=max(vmin_p, 1e-10), vmax=vmax_p)
            cmap = plt.cm.get_cmap('RdBu_r')
            # 取后半段（白→红），表示正势区
            colors = cmap(np.linspace(0.5, 1.0, 256))
            cmap = matplotlib.colors.ListedColormap(colors)

        else:
            # 正负混合：用对称 log 色标
            vabs = max(abs(vmin), abs(vmax))
            linthresh = max(vabs * 0.01, 1e2)
            norm = matplotlib.colors.SymLogNorm(
                linthresh=linthresh,
                linscale=1.0,
                vmin=-vabs,
                vmax=vabs,
                base=10
            )
            cmap = 'RdBu_r'

        plt.imshow(proj.T, origin='lower', extent=extent, cmap=cmap, norm=norm)
        plt.title(title)
        cbar = plt.colorbar()
        cbar.set_label(label)

    elif title.lower().startswith("starvelocity"):
        U = proj[..., ax1]          # 面内 x' 分量
        V = proj[..., ax2]          # 面内 y' 分量
        Vlos = proj[..., axis]
        vlos_min = np.nanmin(Vlos)  # 例如第5百分位数作为vmin，过滤最暗背景
        vlos_max = np.nanpercentile(np.abs(Vlos), 98)
        print(f"vlos_min: {vlos_min}")
        print(f"vlos_max: {vlos_max}")
        sys.stdout.flush()
        vmax_abs = np.nanmax(np.abs(Vlos))
        if not np.isfinite(vmax_abs) or vmax_abs <= 0:
            vmax_abs = 1e-6  # epsilon；单位随你的vel单位
        # 统一一个最小显示范围，防止 TwoSlopeNorm 报错
        vmax_abs = max(vmax_abs, vlos_max, 1e-6)
        vmin_abs = min(vlos_min, -1e-6)
        speed_xy = np.sqrt(U**2 + V**2)
        
        # 底图：速度模长（线性色标）
        norm = matplotlib.colors.TwoSlopeNorm(vmin=-vmax_abs, vcenter=0.0, vmax=vmax_abs)
        im = plt.imshow(Vlos.T, origin='lower', extent=extent, cmap='RdBu_r', norm=norm)
        cbar = plt.colorbar(im); 
        cbar.set_label(r"$v_{\mathrm{los}}\ [{\rm km\ s^{-1}}]$")   
        # 叠加箭头：下采样避免过密
        step = max(1, W // 64)  # 约 32×32 个箭头，可按需改
        # 像素中心坐标网格（与 imshow 对齐）
        x_centers = np.linspace(xmin + 0.5*dx, xmax - 0.5*dx, W)
        y_centers = np.linspace(ymin + 0.5*dy, ymax - 0.5*dy, H)
        Xc, Yc = np.meshgrid(x_centers, y_centers, indexing='ij')

        Xd = Xc[::step, ::step]; Yd = Yc[::step, ::step]
        Ud = U[::step, ::step];   Vd = V[::step, ::step]
        mag = np.sqrt(Ud**2 + Vd**2)
        Uhat = np.divide(Ud, mag, out=np.zeros_like(Ud), where=mag>0)
        Vhat = np.divide(Vd, mag, out=np.zeros_like(Vd), where=mag>0)
        
        # 归一化箭头长度，使视觉更均衡（以90百分位做尺度）
        #scale_ref = np.nanpercentile(mag, 90) if np.isfinite(mag).any() else 1.0

        #base = 0.6 * step * max(dx, dy)              # 每个箭头的“基准长度”
        #Uhat = Ud / (scale_ref + 1e-30) * base
        #Vhat = Vd / (scale_ref + 1e-30) * base
        
        pix = min(dx, dy)        # 一个像素对应的数据长度（取较小者更保守）
        #L   = 2.0 * pix          # 2 像素的箭头长度
        #L = 0.01 * (xmax - xmin)   # 箭头长度约占图宽的1%
        k   = 4.0                 # 想更明显就调大些，比如 6.0
        L   = k * pix
        Ud_plot = Uhat * L
        Vd_plot = Vhat * L
        plt.quiver(Xd, Yd, Ud_plot, Vd_plot, angles='xy', scale_units='xy',
                   minlength=2.0, scale=1.0, width=0.002, headwidth=3, headlength=4, headaxislength=3, color='k')
        plt.title(title)
    elif title.lower().startswith("rho_dm"):
        proj[proj <= 0] = np.nan  
        proj[np.isnan(proj)] = 1e-10 
        pos = proj[np.isfinite(proj) & (proj > 0)]
        vmax = np.nanpercentile(pos, 99.5)                 # 上端仍按分位数
        D = 4.0                                            # 想要的动态范围（dex），调大=更暗
        vmin_floor = vmax / (10**D)
        vmin_data  = np.nanpercentile(pos, 5)              # 保留一些暗部细节
        vmin = max(vmin_data, vmin_floor, 1e-12)

        norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
        cmap = dm_cmap_truncated()  # 你之前的 DM colormap（或任意你用的 cmap）
        im = plt.imshow(proj.T, origin='lower', extent=extent, cmap=cmap, norm=norm)
        cbar = plt.colorbar(im)
        cbar.set_label(r'$\rho_{\rm DM}$')
    elif title.lower().startswith("rho_star"):
        proj[proj <= 0] = np.nan  
        proj[np.isnan(proj)] = 1e-10 
        cmap = 'bone'
        norm = robust_lognorm(proj, p_lo=10, p_hi=99.9)
        im = plt.imshow(proj.T, origin='lower', extent=extent, cmap=cmap, norm=norm)
        cbar = plt.colorbar(im)
        cbar.set_label(r'$\rho_{\star}$')

    elif title.lower().startswith("rho_gas"):
        proj[proj <= 0] = np.nan  
        proj[np.isnan(proj)] = 1e-10 
        cmap = 'viridis'  # 或 'cividis'
        norm = robust_lognorm(proj, p_lo=5, p_hi=99.9)
        im = plt.imshow(proj.T, origin='lower', extent=extent, cmap=cmap, norm=norm)
        cbar = plt.colorbar(im)
        cbar.set_label(r'$\rho_{\rm gas}$')
    else:
        proj[proj <= 0] = np.nan  

        vmin = np.nanmin(proj)
        vmax = np.nanmax(proj)
        #print(f"v_min:{vmin}")
        #print(f"v_max:{vmax}")
        proj[np.isnan(proj)] = 1e-10 
        norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
        plt.imshow(proj.T, origin='lower', cmap='viridis', extent=extent, norm=norm)
        plt.title(title)
        plt.colorbar()

    if z is not None:
        text = f"z = {z:.2f}"
        plt.text(0.95, 0.05, text,
                 transform=plt.gca().transAxes,
                 fontsize=12,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle="round", facecolor="white", edgecolor="black", alpha=0.8))

    plt.xlabel(f"{['X', 'Y', 'Z'][ax1]} [$h^{-1}\,$Mpc]", fontdict = font_label)
    plt.ylabel(f"{['X', 'Y', 'Z'][ax2]} [$h^{-1}\,$Mpc]", fontdict = font_label)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    
def process_and_save(file, save_dir, proj_dir, Data_prepared, Data_saved, z_range = None):
    results = load_grid_data(file, Data_prepared)
    z = results["z"]
    h = results["h"]
    z = float(z)
    h = float(h)
    fname = os.path.splitext(os.path.basename(file))[0] + "_processed.hdf5"
    fname_base = fname.split("hdf5")[0]
    os.makedirs(proj_dir, exist_ok=True)
    if z_range is not None:
        z_min = z_range[0]
        z_max = z_range[1]
    else:
        z_min = 0
        z_max = 999
    
    output_path = os.path.join(save_dir, fname)
    #if z > z_min and z < z_max:
    #    save_to_hdf5(results, Data_saved, output_path)
    if z >= 10.13 and z <= 17.21:
        print(f"z: {z}, h: {h}")
        #for key in ["SFR", "Z_star", "Z_gas", "Potential", "rho_star"]:
        for key in Data_prepared.keys():
            if key == "Z_star":
                weight = results["rho_star"] * results["cell_volume"]
            elif key == "Z_gas":
                weight = results["rho_gas"] * results["cell_volume"]
            else:
                weight = None
            if key != "gridpos":
                plot_projection(
                    results[key], 
                    results["gridpos"], 
                    axis=2,
                    title=key,
                    save_path = os.path.join(proj_dir, f"{key}_{fname_base}.png"),
                    weight=weight,
                    z = z,
                    h = h 
                )
    return output_path

########## Single######
def batch_process_all_snapshots(input_dir, save_dir, proj_dir, Data_prepared, Data_saved, pattern="zoom40kpc_", z_range = None):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(proj_dir, exist_ok=True)
    slices, slices_path = get_zoomin_data(input_dir, pattern)
    print(slices_path)
    for file in tqdm(slices_path, desc="Processing Snapshots"):
        try:
            process_and_save(file, save_dir, proj_dir, Data_prepared, Data_saved, z_range = z_range)
        except Exception as e:
            print(f"❌ Failed to process {file}: {e}")
            continue

    print(f"✅ Finished processing {len(slices_path)} grid files.")
    return slices_path


##########Paralell######
def batch_process_single_file(file, save_dir, proj_dir, Data_prepared, Data_saved, z_range = None):
    try:
        return process_and_save(file, save_dir, proj_dir, Data_prepared, Data_saved, z_range = z_range)
    except Exception as e:
        print(f"❌ Failed to process {file}: {e}")
        return None

def batch_process_all_snapshots_parallel(input_dir, save_dir, proj_dir, Data_prepared, Data_saved, pattern="zoom40kpc_", z_range = None,  n_jobs=-1):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(proj_dir, exist_ok=True)
    for save_name in Data_saved.keys(): 
        if save_name not in  Data_prepared.keys():
            print("Error: Parameters of Saved Data should not large than Prepared Data")
            
            return 0
    slices, slices_path = get_zoomin_data(input_dir, pattern)
    print(slices_path)

    results = Parallel(n_jobs=n_jobs)(
        delayed(batch_process_single_file)(file, save_dir, proj_dir, Data_prepared, Data_saved, z_range = z_range)
        for file in tqdm(slices_path, desc="Processing Snapshots")
    )

    print(f"✅ Finished processing {len([r for r in results if r is not None])} grid files.")
    return slices_path


slices, slices_path = get_zoomin_data(directory_path)
Data_prepared = {
    "gridpos": "GridPos",
    "Potential": "Potential",
    "SFR": "StarFormationRate",
    "Z_star": "StarMetallicity",
    "Z_gas": "GasMetallicity",
    "rho_DM": "DMDensity",
    "rho_gas": "GasDensity",
    "rho_star": "StarDensity",
    "StarVelocity": "StarVelocity"
}
Data_saved = {
    "gridpos": "GridPos",
    "Potential": "Potential",
    "SFR": "StarFormationRate",
    "rho_star": "StarDensity",
    "StarVelocity": "StarVelocity"
}


#batch_process_all_snapshots(directory_path, Data_storage, Figure_storage, Data_required, pattern="zoom40kpc_")

batch_process_all_snapshots_parallel(directory_path, Data_storage, Figure_storage, Data_prepared, Data_saved, pattern="zoom40kpc_", z_range = [3.5, 5], n_jobs = 1)