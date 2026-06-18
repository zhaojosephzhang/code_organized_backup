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
import re

from scipy.spatial import cKDTree
import numpy as np
import gc
import ast
font_label = {
    'family': 'serif',
    'size': 20
}

tick_size = 16

font_legend= {
    'family': 'serif',
    'size': 16
}
##################################
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24
SPHmasstocgs = 1.989e+43
Mpctocm = 3.085e24
u2t = 2/3*0.588*1.67e-24/1.38e-16 * 1e10
Omega_m = 0.3099
Omega_Lamda = 0.6901
Omega_b = 0.04889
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
plt.figure(figsize=(12, 7))
plt.plot(qxy,Fxy)
plt.xlabel(r"$q_{xy}$")
plt.ylabel(r"$F_{xy}$")
plt.close()

######################L500N1024#################
# sim name, snapshot file, FoF file.
######################L500N1024#################
# sim name, snapshot file, FoF file.

# 基础路径
base_path_noAGN = "/sqfs/work/hp240141/z6b340/Data/L100N1024_NoBH/output/"
base_path_fiducial = "/sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output/"
storage_path_noAGN = "/sqfs/work/hp240141/z6b340/results/phase_diagram/NoAGN"
storage_path_fiducial = "/sqfs/work/hp240141/z6b340/results/phase_diagram/Fiducial"
if not os.path.exists(storage_path_noAGN):
    # 创建目录
    os.makedirs(storage_path_noAGN)
if not os.path.exists(base_path_fiducial):
    # 创建目录
    os.makedirs(base_path_fiducial)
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

snapfile = [
           ["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_020/fof_subhalo_tab_020"],
           ["/sqfs/work/hp230089/z6b340/Data/L25N512_fiducial/fiducial-N512/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L25N512_fiducial/fiducial-N512/groups_020/fof_subhalo_tab_020"],
           ["/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/snapshot_100", "/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/groups_100/sub_100"],
           ["/sqfs/work/hp230089/z6b340/Data/L500N1024/snapshot_024/snapshot_024", "/sqfs/work/hp230089/z6b340/Data/L500N1024/snapshot_024/groups_024/sub_024"]
           ]
snapfile = [
    ["/sqfs/work/user_work/Data/L100N1024_Fiducial_v1/output/snapdir_008/snapshot_008", "/root/jupyter_notebook/user_work/Data/L100N1024_Fiducial_v1/output/groups_008/fof_subhalo_tab_008"],
    ]

# 获取两个路径下的 snapshots 列表
#AGN_info = ["fiducial", "noAGN"]
default_AGN_info = "n"
if len(sys.argv)==1:
    AGN_info = default_AGN_info
elif len(sys.argv)==2:
    AGN_info = sys.argv[1]
else:
    print("Wrong Input Values:")
    print("Input Example: <python3 phase_diagram.py f>")
print(f"AGN_info: {AGN_info }")

snapshots_noAGN = get_snapshots(base_path_noAGN)
snapshots_fiducial = get_snapshots(base_path_fiducial)
if AGN_info == "n":
    AGN_info = "noAGN"
    snapshots_used = snapshots_noAGN 
    storage_path = storage_path_noAGN
    base_path = base_path_noAGN
elif AGN_info == "f":
    AGN_info = "fiducial"
    snapshots_used = snapshots_fiducial
    storage_path = storage_path_fiducial
    base_path = base_path_fiducial
else:
    print("Wrong AGN_info are inputted, only <n> or <f> can be used")


# 打印结果
print("Snapshots for noAGN:")
print(snapshots_noAGN)
print("\nSnapshots for fiducial:")
print(snapshots_fiducial)
print("\nUsing Snapshots:")
print(snapshots_used)
# set alias name
#Dataname = ["25 Mpc", "50 Mpc", "100 Mpc", "500 Mpc"]
# set alias name
alias_snap = {
    "rho": "PartType0/Density",
    #"u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates"
    #"dmpos": "PartType1/Coordinates",
    #"starpos": "PartType4/Coordinates",
    #"smoothlen": "PartType0/SmoothingLength"
}

alias_frac = {    
    #"f_HI": "PartType0/HI",
    #"f_HII": "PartType0/HII",
    "f_e": "PartType0/ElectronAbundance"
    #"f_HeI": "PartType0/HeI",
    #"f_HeII": "PartType0/HeII",
    #"f_HeIII": "PartType0/HeIII",
    #"f_DI": "PartType0/DI",
    #"f_DII": "PartType0/DII",
    #"f_H2I": "PartType0/H2I",
    #"f_H2II": "PartType0/H2II"
}

alias_T = {
     "T": "PartType0/Temperature"
}  

alias_mass = {
    "sphmass": 0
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
    "haloMV": "Group/Group_M_Crit200",
    #"Groupmasstype": "Group/GroupMassType"
   # "GroupID": "IDs"
}

alias_subfind = {
    "subhalopos": "Subhalo/SubhaloPos",
    "subhalomass": "Subhalo/SubhaloMass"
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
    "subhalolen" : "0",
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
    "subhalolen" : "0",
    "haloRV" : "-1",
    "haloMV": "-1"
}

# radial bin of log(r[Mpc])
Xbins = np.linspace(-2, 1, num=20)
Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2
# ----------------------------------------#
# initialization
#data = [{} for i in range(len(snapfile))]
#for i in range(len(snapfile)):
#    for key in alias_snap.keys():
#        data[i][key] = np.empty((0, 3))
#    for key in alias_mass.keys():
#        data[i][key] = np.empty((0, 3))
#    for key in alias_frac.keys():
#        data[i][key] = np.empty((0, 3))
#    for key in alias_T.keys():
#        data[i][key] = np.empty((0, 3))
#    for key in alias_fof.keys():
#        data[i][key] = np.empty((0, 3))
#    for key in alias_subfind.keys():
#        data[i][key] = np.empty((0, 3))
# load header, particle and halo data
Boxsize = []


print(f"    {int(len(snapshots_used))}")
sys.stdout.flush()
for i in range(0, int(len(snapshots_used)), 2):
    data = {}
    for key in alias_snap.keys():
        data[key] = np.empty((0, 3))
    for key in alias_mass.keys():
        data[key] = np.empty((0, 3))
    for key in alias_frac.keys():
        data[key] = np.empty((0, 3))
    for key in alias_T.keys():
        data[key] = np.empty((0, 3))
    for key in alias_fof.keys():
        data[key] = np.empty((0, 3))
    for key in alias_subfind.keys():
        data[key] = np.empty((0, 3))
    
    snapfile_current = base_path + snapshots_used[i]
    group_current = base_path + snapshots_used[i+1]
    continue_outer_loop = False  # 标志变量，用来控制何时跳到外层循环的下一个迭代
    print("\nstart reading data of {}...".format(snapfile_current))
    try:
        fname = "{}.hdf5".format(snapfile_current)
        f = h5py.File(fname, "r")
    except:
        fname = "{}.0.hdf5".format(snapfile_current)
        f = h5py.File(fname, "r")
    # load header
    a = f["Header"].attrs["Time"]
    try: 
        h = f["Header"].attrs["HubbleParam"]
        Omega_0 = f["Header"].attrs["Omega0"]
        OmegaLambda = f["Header"].attrs["OmegaLambda"]
    except KeyError:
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
    #Boxsize = f["Header"].attrs["BoxSize"]
    Boxsize.append(f["Header"].attrs["BoxSize"])
    print("Total number of particles: {}".format(NumPart_Total))
    nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    try: 
        SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
        SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
    except KeyError:
        SPHdensitytocgs = f['PartType0']["Density"].attrs["to_cgs"]
        SPHmasstocgs = f['PartType0']['Masses'].attrs["to_cgs"]
    f.close()
    # load particle data
    for j in range(nfile):
        if nfile == 1:
            fname = "{}.hdf5".format(snapfile_current)
        else:
            fname = "{}.{}.hdf5".format(snapfile_current, j)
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
            if i == 0 and key == "haloRV" :
                print(f"array: {array}")
                sys.stdout.flush()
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
                data[key] = np.append(data[key], array)
            else:
                # vector value
                data[key] = np.vstack((data[key], array))
                print("loading {}".format(key))
                sys.stdout.flush()
            if i == 0 and key == "haloRV" :
                print(f"array: {array}")
                sys.stdout.flush()
            del array
        for key in alias_frac.keys():
            array = np.array(f[alias_frac[key]])
            if len(np.shape(array)) == 1:
                array = np.array(f[alias_frac[key]])
                # scalar value
                data[key] = np.append(data[key], array)
            else:
                # vector value
                array = np.array(f[alias_frac[key]])
                data[key] = np.vstack((data[key], array))
            del array
        for key in alias_T.keys():
            print("loading {}.\n\tmultipling by a^0 h^-0 to get physical value".format(key))
                # load particle mass from particle data
            sys.stdout.flush()
            array = np.array(f["{}".format(alias_T[key])])
            data[key] = np.append(data[key], array)
            del array
        for key in alias_mass.keys():
            print(
                "loading {}.\n\tmultipling by a^0 h^-1 to get physical value".format(key))
            sys.stdout.flush()
            if MassTable[alias_mass[key]] == 0:
                # load particle mass from particle data
                array = np.array(f["PartType{}/Masses".format(alias_mass[key])])
                array *= h**-1
                data[key] = np.append(data[key], array)
            else:
                array = np.full(
                    NumPart_ThisFile[alias_mass[key]], MassTable[alias_mass[key]])
                data[key] = np.append(data[key], array)
            del array
        f.close()
    try:
        fname = "{}.hdf5".format(group_current)
        f = h5py.File(fname, "r")
    except:
        fname = "{}.0.hdf5".format(group_current)
        f = h5py.File(fname, "r")
    try:
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    except:
        nfile = f["Header"].attrs["NumFiles"]
    f.close()
    print(f"nfile:{nfile}")
    sys.stdout.flush()
    for j in range(nfile):
        if nfile == 1:
            fname = "{}.hdf5".format(group_current)
        else:
            fname = "{}.{}.hdf5".format(group_current, j)
        f = h5py.File(fname, "r")
        for key in alias_fof.keys():
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_fof[key]].attrs["a_scaling"], f[alias_fof[key]].attrs["h_scaling"]))
                sys.stdout.flush()
            except: 
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
                sys.stdout.flush()
            #print(f"j: {j}")
            #sys.stdout.flush()
            #print(f"f.keys: {f.keys}")
            #sys.stdout.flush()
            #print(f"key: {key}")
            #sys.stdout.flush()
            #print(f"alias_fof[key]: {alias_fof[key]}")
            #sys.stdout.flush()
            try:
                array = np.array(f[alias_fof[key]])
            except:
                continue_outer_loop = True  # 设置标志变量
                print(f"jump for file {i} for key {key}")
                sys.stdout.flush()
                continue
            #if continue_outer_loop:
            #    continue  # 跳到外层循环的下一个迭代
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
                data[key] = np.append(data[key], array)
            else:
                # vector value
                data[key] = np.vstack((data[key], array))
            del array
        #for key in alias_subfind.keys():
        #    try:
        #        print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_subfind[key]].attrs["a_scaling"], f[alias_subfind[key]].attrs["h_scaling"]))
        #        sys.stdout.flush()
        #    except: 
        3      #  print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
        #        sys.stdout.flush()
        #    array = np.array(f[alias_subfind[key]])
        #    try:
        #        array *= a**f[alias_fof[key]].attrs["a_scaling"]
        #        array *= h**f[alias_fof[key]].attrs["h_scaling"]
        #    except:
        #        if int(a_scaling[key]) == 0 and int(h_scaling[key]) == 0:
        #            array = array
        #        else:
        #            array *= a**int(a_scaling[key])
        #            array *= h**int(h_scaling[key])
        #    if len(np.shape(array)) == 1:
        #        # scalar value
        #        data[i][key] = np.append(data[i][key], array)
        #    else:
                # vector value
        #        data[i][key] = np.vstack((data[i][key], array))
        #    del array
        f.close()
   

    #made temperature bin 
    T = np.log10(data["T"].astype(np.float32))
    T_min = np.min(T)
    T_max = np.max(T)
    
    z = 1/a - 1
    T_bins = np.linspace(T_min,T_max,200)
    #h = 0.6774
    rho_crit = 1.8788*10**-26*h**2*10**3/100**3
    #rho_crit = 9.2*10**-30
    rho_mean = Omega_b*rho_crit*(1+z)**3
    
    mb_crit =  rho_mean*(Boxsize[0]*MpcTocm/h)**3/solartog/1e10
    #made density bin 
    SPHrho = data["rho"].astype(np.float32)*SPHdensitytocgs

    rho = np.log10(SPHrho)
    rho_min = np.min(rho)
    rho_max = np.max(rho)
    rho_bins = np.linspace(rho_min, rho_max,1000)
    #rho_mean = SPHrho.sum()/(len(SPHrho))
    n_H = SPHrho/mH
    rho_rb = SPHrho/rho_mean

    rho_rb = np.log10(rho_rb)
    rho_rb_min = np.min(rho_rb)
    rho_rb_max = np.max(rho_rb)
    rho_rb_bins = np.linspace(rho_rb_min, rho_rb_max,1000)
    def Grid_sort(m,a,b,C,D,E):
        from bisect import bisect_left, bisect_right
        #a,b are values
        #M,C are bins
        #E is grid
        print(len(E))
        for i in range(len(a)):
            i1 = bisect_right(C, a[i])
            if i1 >= 99:
                i1 = 98
            i2 = bisect_right(D, b[i])
            if i2 >= 99:
                i2 = 98
            E[i1][i2]+=m[i]
            #print(i1)
        return E    

    #for i in range(len(data["sphmass"])):     #找出T-rho网格中对应的总质量
        #if data["rho"]
    plt.figure()
    GridMasses = np.zeros((len(T_bins)-1, len(rho_bins)-1))
    #rho_rb = da.from_array(rho_rb, chunks=1000000)
    #T = da.from_array(T, chunks=1000000)
    GridMasses, rhoedges, Tedges = histogram2d(rho_rb, T, bins = [rho_rb_bins, T_bins], weights = (data["sphmass"]/mb_crit))
    GridMasses = GridMasses.astype(np.float32)
    GridMasses = GridMasses.T + 1e-10
    R, TT = np.meshgrid(rhoedges, Tedges)
    log10_nH = np.log10(10**R*rho_mean/mH)
    hh = plt.pcolormesh(R, TT, GridMasses, cmap='rainbow', norm = colors.LogNorm())
    plt.axvline(3.5, color = "r", label="density boundary", lw = 2)
    plt.axhline(4, color = "y", label="T boundary", lw = 2)
    plt.ylim(top = 8.5)
    plt.xlabel(r"log$_{10}\,\rho_b/\overline{\rho}_b$", fontdict = font_label)
    plt.ylabel(r"log$_{10}\,T$ (K)", fontdict = font_label)
    plt.tick_params(labelsize = tick_size)
    cb = plt.colorbar(hh)
    cb.set_label('log$_{10}$ $m_b/m_{b, crit}$', fontdict = font_label)#设置colorbar的标签字体
    cb.ax.tick_params(labelsize = tick_size)

    ax = plt.gca()
    secax = ax.secondary_xaxis('top', functions=(
        lambda x: x + np.log10(rho_mean) - np.log10(mH),
        lambda x: x - (np.log10(rho_mean) - np.log10(mH))
    ))
    secax.set_xlabel(r"log$_{10}\,n_{\mathrm{H}}$ [cm$^{-3}$]", fontdict=font_label)
    secax.tick_params(labelsize=tick_size)
    #plt.ylim(bottom = 0.2, top = 8.6)
    plt.savefig(f"{storage_path}/rho-T_{Boxsize[0]}_{AGN_info}_z{z}.png", bbox_inches="tight", dpi = 400)
    plt.show()
    plt.close()
    del rho_rb, T, GridMasses
    gc.collect()