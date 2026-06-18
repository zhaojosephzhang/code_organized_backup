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


##################################
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24


font = {
    'family': 'serif',
    'size': 16
}

f = h5py.File("/sqfs/work/hp230089/z6b340/code/halomass_100.h5",'r')
HaloMass = np.array(f['Halomass'])
#mfunc_press74 = np.array(f['mfunc_press74'])
#mfunc_tinker08 = np.array(f['mfunc_tinker08'])
f.close()
from colossus.cosmology import cosmology
from colossus.lss import mass_function

cosmology.setCosmology('WMAP9')


# 对Halomass数据进行排序并重新排列mfunc_so数据
sorted_indices = np.argsort(HaloMass)
Halomass_sorted = HaloMass[sorted_indices]*1e10

########################data



Halomass_model = np.linspace(Halomass_sorted[0], Halomass_sorted[-1], 1000)
rho_0 = 3.74*10**4
h = 0.6774
BoxLenth = 100

mfunc_vir_tinker = mass_function.massFunction(Halomass_model, 0.0, mdef = 'vir', model = 'tinker08',q_out = 'dndlnM')
mfunc_fof_press = mass_function.massFunction(Halomass_model, 0.0, mdef = 'fof', model = 'press74',q_out = 'dndlnM')
########################data
Halomass_Unit = Halomass_sorted
log_halomass = np.log(Halomass_Unit + 1)
log10_halomass = np.log10(Halomass_Unit + 1)
# 假设你有一个名为halo_counts的数组，用于统计每个mass bin中halo的数量
# 在这里，我们使用了10个bins
bin_counts, bin_edges = np.histogram(log_halomass, bins=10)
log_bin_centers = bin_edges[:-1] + np.diff(bin_edges) / 2
dlnM = np.diff(bin_edges)
bin_centers = np.exp(log_bin_centers)
# 计算每个bin的宽度dlnM

mass = 10.0 ** np.linspace(
    np.log10(np.amin(Halomass_Unit)), np.log10(np.amax(Halomass_Unit)), 10
)
dndlnm = (
    np.array(
        [
            len(np.where((np.log(Halomass_Unit) >= i) & (np.log(Halomass_Unit) < i + 1.0))[0])
            for i in np.log(mass)
        ]
    )
    / (BoxLenth/h)**3
)

# 计算数密度dm/dlnM
#dn_dlnM = (bin_counts)/(BoxLenth/h)**3
plt.plot(mass, dndlnm, label='Simulation')
#plt.plot(bin_centers, dn_dlnM, label='Simulations')
plt.plot(Halomass_model  , mfunc_vir_tinker , label='Tinker08 (vir)')
plt.plot(Halomass_model  , mfunc_fof_press , label='Press74 (fof)')
#plt.plot(Halomass_sorted , mfunc_vir_seppi, label='Seppi20 (vir)')
# 设置字体和字号的字典

plt.xlabel('Halomass ($M_\odot$)', fontdict=font)
plt.ylabel('dn/d$\ln$(M) ($(\mathrm{Mpc}/h)^{-3}$)', fontdict=font)
plt.xscale('log')
plt.yscale('log')
# 设置刻度的字体和字号
plt.tick_params(axis='x', labelsize=14)
plt.tick_params(axis='y', labelsize=14)
plt.legend()
plt.title('Halomass Function')
plt.show()
plt.savefig('Halomass_Function_100', bbox_inches="tight", dpi = 600)