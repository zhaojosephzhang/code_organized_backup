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
import scipy
import time
from scipy.spatial import cKDTree
import numpy as np
from scipy.optimize import root_scalar
import numpy as np
from scipy.integrate import quad
from joblib import Parallel, delayed
import multiprocessing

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
directory_path = "/sqfs/work/hp230089/z6b340/results/"
all_DM = h5py.File(directory_path + 'all_ne_DM_2RV_N500_B500.h5')
colors = {
    '3.16e+10-3.16e+11': 'b',
    '3.16e+11-3.16e+12': 'g',
    '3.16e+12-3.16e+13': 'r',
    '3.16e+13-3.16e+14': 'c',
    '3.16e+14-3.16e+15': 'm',
    '3.16e+15-3.16e+16': 'y'
}
linestyles = ['-', '--', '-.', ':']
Boxsize = [500]
for i, snapfile in enumerate(all_DM):
    plt.figure(figsize=(10, 8))
    #plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("b/r$_{v}$", fontsize=17)
    plt.ylabel(r"log$_{10}$DM [pc cm$^{-3}$]", fontsize=17)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    for k, mass_range_key in enumerate(all_DM[snapfile].keys()):
        formatted_key = format_mass_range(mass_range_key)
        DM_list = []
        b_values =np.linspace(0,2,20)
        for j in all_DM[snapfile][mass_range_key].keys():
            DM = all_DM[snapfile][mass_range_key][j]["DM"]
            DM_list.append(DM)

        DM_list_array = np.array(DM_list)
        std_curve_lower, std_curve_upper = calculate_error_bands(DM_list_array)
        log_mean_curve = log_mean_without_zeros(DM_list_array)
        # 选择颜色和线条样式
        color = colors[mass_range_key]
        linestyle = linestyles[0]
        
        # 绘制中值曲线
        plt.plot(b_values, log_mean_curve, label=f'$M_\mathrm{{H}}$ = ${formatted_key} \mathrm{{M}}_{{\odot}}$',
                 color=color, linestyle=linestyle)
        plt.fill_between(b_values, std_curve_lower, std_curve_upper, color=color, alpha=0.5)
            # 获取当前图例的 handles 和 labels
    handles, labels = plt.gca().get_legend_handles_labels()

    # 反转 handles 和 labels 的顺序
    handles = handles[::-1]
    labels = labels[::-1]
    plt.axvline(x=1, color='blue', linestyle='--', label = 'Viral radius')
    plt.legend(handles, labels, fontsize=13)
    plt.savefig(f"Combined_DM_Median_Curves_{Boxsize[i]}_new.png", bbox_inches="tight", dpi=400)
    plt.show()

