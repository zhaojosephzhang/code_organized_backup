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
import gc
from scipy.spatial import cKDTree
import numpy as np


##################################
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24
MsunTog = 1.988*10**33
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

def create_grid_indices(data, grid_size, boxsize):
    num_grids = int(np.prod(grid_size))
    grid_indices = {particle_type: {} for particle_type in ["sphpos", "dmpos", "starpos"]}
    
    for particle_type in ["sphpos", "dmpos", "starpos"]:
        positions = data[particle_type]*h
        for i in range(num_grids):
            grid_indices[particle_type][i] = []

        for idx, pos in enumerate(positions):
            if idx % 10000000 == 0:
                print(f"Processing particle type: {particle_type}, Index: {idx}")
                sys.stdout.flush()
            grid_x, grid_y, grid_z = calculate_grid_coordinates(pos, grid_size, boxsize)
            grid_index = calculate_grid_index(grid_x, grid_y, grid_z, grid_size)
            grid_indices[particle_type][grid_index].append(idx)
    
    return grid_indices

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

######################L500N1024################# 
# sim name, snapshot file, FoF file.
snapfile = [
    #["/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/snapshot_100", "/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/groups_100/sub_100"],
    #["/sqfs/work/hp230089/z6b340/Data/L500N1024/snapshot_024/snapshot_024", "/sqfs/work/hp230089/z6b340/Data/L500N1024/snapshot_024/groups_024/sub_024"]
    #["/sqfs/work/hp230089/z6b340/Data/L25N512_fiducial/fiducial-N512/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L25N512_fiducial/fiducial-N512/groups_020/fof_subhalo_tab_020"]
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_020/fof_subhalo_tab_020"],
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_noAGN/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L50N512_noAGN/groups_020/fof_subhalo_tab_020"],
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_019/snapshot_019", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_019/fof_subhalo_tab_019"],
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_noAGN/snapdir_015/snapshot_015", "/sqfs/work/hp230089/z6b340/Data/L50N512_noAGN/groups_015/fof_subhalo_tab_015"]
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_018/snapshot_018", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_018/fof_subhalo_tab_018"],
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_017/snapshot_017", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_017/fof_subhalo_tab_017"],
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_016/snapshot_016", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_016/fof_subhalo_tab_016"],
    #["/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/snapdir_015/snapshot_015", "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/groups_015/fof_subhalo_tab_015"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data//L100N512_noAGN/groups_020"],
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_015/snapshot_015", "/sqfs/work/hp230089/z6b340/Data//L100N512_noAGN/groups_015"]
    ]

snapfile = [
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_018/snapshot_018", "/sqfs/work/hp230089/z6b340/Data//L100N512_noAGN/groups_018/fof_subhalo_tab_018"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_015/snapshot_015", "/sqfs/work/hp230089/z6b340/Data//L100N512_noAGN/groups_015/fof_subhalo_tab_015"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/groups_020/fof_subhalo_tab_020"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_020/snapshot_020", "/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/groups_020/fof_subhalo_tab_020"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/snapdir_018/snapshot_018", "/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/groups_018/fof_subhalo_tab_018"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/snapdir_015/snapshot_015", "/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/groups_015/fof_subhalo_tab_015"]
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_015/snapshot_015", "/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/groups_015/fof_subhalo_tab_015"],
    #["/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/snapdir_018/snapshot_018", "/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/groups_018/fof_subhalo_tab_018"]
    #["/sqfs/work/hp240141/z6b340/Data/L50N512_fiducial_v1/snapdir_020/snapshot_020", "/sqfs/work/hp240141/z6b340/Data/L50N512_fiducial_v1/groups_020/fof_subhalo_tab_020"],
    #["/sqfs/work/hp240141/z6b340/Data/L50N512_fiducial_v2/snapdir_020/snapshot_020", "/sqfs/work/hp240141/z6b340/Data/L50N512_fiducial_v2/groups_020/fof_subhalo_tab_020"]
    ["/sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output/snapdir_019/snapshot_019", "/sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output/groups_020/fof_subhalo_tab_019"],
    ["/sqfs/work/hp240141/z6b340/Data/L100N1024_NoBH/output/snapdir_020/snapshot_019", "/sqfs/work/hp240141/z6b340/Data/L100N1024_NoBH/output/groups_020/fof_subhalo_tab_019"]
    ]

# set alias name
alias_snap = {
    "rho": "PartType0/Density",
    #"u": "PartType0/InternalEnergy",
    "T": "PartType0/Temperature",
    "sphpos": "PartType0/Coordinates",
    "dmpos": "PartType1/Coordinates",
    "starpos": "PartType4/Coordinates",
    "smoothlen": "PartType0/SmoothingLength",
    "SFR": "PartType0/StarFormationRate",
    "SFT": "PartType4/StellarFormationTime"
}

alias_frac = {    
    "n_HI": "PartType0/HI",
    "n_HII": "PartType0/HII",
    "n_e": "PartType0/ElectronAbundance",
    #"n_HeI": "PartType0/HeI"
    #"n_HeII": "PartType0/HeII",
    #"n_HeIII": "PartType0/HeIII",
    #"n_DI": "PartType0/DI",
    #"n_DII": "PartType0/DII",
    #"n_H2I": "PartType0/H2I",
    #"n_H2II": "PartType0/H2II"
    "Z_sph": "PartType0/Metallicity",
    "Z_star": "PartType4/Metallicity",
    "CE_O": "PartType0/CELibOxygen",
    "CE_Fe": "PartType0/CELibIron"
 }

alias_T = {
    # "T": "PartType0/Temperature"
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
    "haloRV": "Group/Group_R_Crit200",
    "haloMV": "Group/Group_M_Crit200",
    "haloRV_mean": "Group/Group_R_Mean200",
    "haloMV_mean": "Group/Group_M_Mean200"
}

alias_subfind = {
    "subhalopos": "Subhalo/SubhaloPos",
    "subhalomass": "Subhalo/SubhaloMass",
    #"subhaloGrNr": "Subhalo/SubhaloGrNr",
    #"subhaloparent": "Subhalo/SubhaloParent",
    "subhalolen" : "Subhalo/SubhaloLen"
    
}

a_scaling = {
    "rho": "-3",
    "u": "0",
    "sphpos": "1",
    "dmpos": "1",
    "starpos": "1",
    "bhpos": "1",
    "smoothlen": "1",
    "SFR": "0",
    "SFT": "0",
    "T": "0",
    "sphmass": "0",
    "dmmass": "0",
    "starmass": "0",
    "bhmass": "0",
    "bhMdot": "0",
    "Z_sph": "0",
    "Z_star": "0",
    "CE_O": "0",
    "CE_Fe": "0",
    "halopos": "1",
    "halomass": "0",
    "halolen": "0",
    "halonum": "0",
    "halo0": "0",
    "subhalopos": "1",
    "subhalomass": "0",
    "subhalBHMmax": "0",
    "subhalolen" : "0",
    "haloRV" : "1",
    "haloMV": "0",
    "halobhM": "0",
    "haloRV_mean": "1",
    "haloMV_mean": "0",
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
    "SFR": "0",
    "SFT": "0",
    "T": "0",
    "sphmass": "-1",
    "dmmass": "-1",
    "starmass": "-1",
    "bhmass": "-1",
    "bhMdot": "0",
    "Z_sph": "0",
    "Z_star": "0",
    "CE_O": "-1",
    "CE_Fe": "-1",
    "halopos": "0",
    "halolen": "0",
    "halonum": "0",
    "halo0": "0",
    "subhalopos": "0",
    "subhalomass": "0",
    "subhalBHMmax": "0",
    "subhalolen" : "0",
    "haloRV" : "-1",
    "halomass": "-1",
    "haloMV": "-1",
    "halobhM": "-1",
    "haloRV_mean": "-1",
    "haloMV_mean": "-1",
    "Groupmasstype": "-1",
    "GroupID": "0",
    "sphID": "0",
    "dmID": "0",
    "starID": "0"
    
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
    continue_outer_loop = False  # 标志变量，用来控制何时跳到外层循环的下一个迭代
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
            fname = "{}.hdf5".format(snapfile[i][0])
        else:
            fname = "{}.{}.hdf5".format(snapfile[i][0], j)
        f = h5py.File(fname, "r")
        NumPart_ThisFile = f["Header"].attrs["NumPart_ThisFile"]
        print("\nreading {}th file.".format(j))
        print("Number of particles in this file: {}".format(NumPart_ThisFile))
        batch_size = 10000000  # 每批读取一千万个粒子，可根据内存调整
        for key in alias_snap.keys():
            dset = f[alias_snap[key]]
            total_particles = dset.shape[0]
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(
                    key, f[alias_snap[key]].attrs["a_scaling"], f[alias_snap[key]].attrs["h_scaling"]))
                sys.stdout.flush()
                a_pow = int(f[alias_snap[key]].attrs.get("a_scaling", a_scaling[key]))
                h_pow = int(f[alias_snap[key]].attrs.get("h_scaling", h_scaling[key]))
            except:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(
                    key, a_scaling[key], h_scaling[key]))
                sys.stdout.flush()
                a_pow = int(a_scaling[key])
                h_pow = int(h_scaling[key])

            for start in range(0, total_particles, batch_size):
                end = min(start + batch_size, total_particles)
                chunk = dset[start:end]

                if a_pow != 0:
                    chunk *= a ** a_pow
                if h_pow != 0:
                    chunk *= h ** h_pow

                if len(chunk.shape) == 1:
                    data[i][key] = np.append(data[i][key], chunk)
                else:
                    data[i][key] = np.vstack((data[i][key], chunk))
                    print("loaded chunk of {}".format(key))
                    sys.stdout.flush()

                del chunk
                gc.collect()
            if i == 0 and key == "haloRV" :
                print(f"array: {array}")
                sys.stdout.flush()
            #del array
        for key in alias_frac.keys():
            dset = f[alias_frac[key]]
            total_particles = dset.shape[0]
            for start in range(0, total_particles, batch_size):
                end = min(start + batch_size, total_particles)
                chunk = dset[start:end]
                if chunk.ndim == 1:
                    data[i][key] = np.append(data[i][key], chunk)
                else:
                    data[i][key] = np.vstack((data[i][key], chunk))
                del chunk
                import gc
                gc.collect()

        for key in alias_T.keys():
            print("loading {}.\n\tmultipling by a^0 h^-0 to get physical value".format(key))
            sys.stdout.flush()
            dset = f[alias_T[key]]
            total_particles = dset.shape[0]
            for start in range(0, total_particles, batch_size):
                end = min(start + batch_size, total_particles)
                chunk = dset[start:end]
                data[i][key] = np.append(data[i][key], chunk)
                del chunk
                import gc
                gc.collect()
        for key in alias_mass.keys():
            print("loading {}.\n\tmultipling by a^0 h^-1 to get physical value".format(key))
            sys.stdout.flush()
            if MassTable[alias_mass[key]] == 0:
                # 从粒子数据中读取质量
                dset = f["PartType{}/Masses".format(alias_mass[key])]
                total_particles = dset.shape[0]
                for start in range(0, total_particles, batch_size):
                    end = min(start + batch_size, total_particles)
                    chunk = dset[start:end] * h**-1
                    data[i][key] = np.append(data[i][key], chunk)
                    del chunk
                    import gc
                    gc.collect()
            else:
                # 固定质量，全用 fill 构造
                fixed_mass = MassTable[alias_mass[key]]
                count = NumPart_ThisFile[alias_mass[key]]
                array = np.full(count, fixed_mass)
                data[i][key] = np.append(data[i][key], array)
                del array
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
        nfile = f["Header"].attrs["NumFiles"]
    f.close()
    print(f"nfile:{nfile}")
    sys.stdout.flush()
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
   
#computing radial profiles
# log radius
for i in range(len(snapfile)):
    r2 \
        = (data[i]["sphpos"].T[0] - data[i]["halopos"][0][0])**2\
        + (data[i]["sphpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["sphpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["sphlogr"] = np.log10(np.sqrt(r2))
    #sphX = data[i]["sphpos"].T[0] 
    #sphY = data[i]["sphpos"].T[1] 
    #sphZ = data[i]["sphpos"].T[2] 
    r2 \
        = (data[i]["dmpos"].T[0] - data[i]["halopos"][0][0])**2 \
        + (data[i]["dmpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["dmpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["dmlogr"] = np.log10(np.sqrt(r2))
    r2 \
        = (data[i]["starpos"].T[0] - data[i]["halopos"][0][0])**2 \
        + (data[i]["starpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["starpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["starlogr"] = np.log10(np.sqrt(r2))

# initialize profile dictionary
profile = [{} for i in range(len(snapfile))]

#################Halo_mass############
from colossus.cosmology import cosmology
from colossus.lss import mass_function
HaloMass = []
HaloRV = []
HaloMV = []
HaloRV_mean = []
HaloMV_mean = []
HaloMass0 = []
HaloRV0 = []
mfunc_tinker08 = []
mfunc_press74 = []
for i in range(len(snapfile)):
    HaloMass.append(data[i]['halomass'])
    HaloMV.append(data[i]['haloMV'])
    HaloRV.append(data[i]['haloRV'])
    HaloMV_mean.append(data[i]['haloMV_mean'])
    HaloRV_mean.append(data[i]['haloRV_mean'])
    print("Halomass0 = ", HaloMass[i][0])
    print("HaloMV = ", HaloMV[i][0])
    print("HaloRV = ", HaloRV[i][0])
    print("len_HaloRV = ", len(HaloRV[i]))
    print("HaloMV_mean = ", HaloMV_mean[i][0])
    print("HaloRV_mean = ", HaloRV_mean[i][0])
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
#u2t = 2/3*0.588*1.67e-24/1.38e-16 * 1e10
#for i in range(len(snapfile)):
    #NT = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      #weights=data[i]["u"] * u2t)[0]
    #N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
    #profile[i]["temperature"] = NT / N

#for i in range(len(snapfile)):
#    NT = np.histogram(data[i]["sphlogr"], bins=Xbins,
#                      weights=data[i]["T"])[0]
#    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
#    profile[i]["temperature"] = NT / N
# pressure profile
# P[Msun km^2/s^2 / Mpc^3] = (gamma - 1) * 1e10 * rho[10^10 Msun/Mpc^3] * u[km^2/s^2]
#for i in range(len(snapfile)):
#    NP = np.histogram(data[i]["sphlogr"], bins=Xbins,
#                      weights=2/3 * 1e10 * data[i]["rho"] * data[i]["u"])[0]
#    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
#    profile[i]["pressure"] = NP / N
# entropy profile
# S = (gamma - 1) * rho^(1 - gamma) * u
#for i in range(len(snapfile)):
#    NS = np.histogram(data[i]["sphlogr"], bins=Xbins,
#                      weights=2/3 * data[i]["rho"]**(-2/3) * data[i]["u"])[0]
#    N = np.histogram(data[i]["sphlogr"], bins=Xbins)[0]
#    profile[i]["entropy"] = NS / N
#ionization fraction profile
#ionization fraction profile

for i in range(len(snapfile)):
    SPHmass_o = data[i]["sphmass"]
    SPHmass_cgs = SPHmass_o*SPHmasstocgs
    F_e = data[i]["n_e"]
    F_HI = data[i]["n_HI"]
    #F_HII = data[i]["n_HII"]
    #F_DI = data[i]["n_DI"]
    #F_DII = data[i]["n_DII"]
    #F_H2I = data[i]["n_H2I"]
    #F_H2II = data[i]["n_H2II"]
    #F_HeI = data[i]["n_HeI"]
    #F_HeII = data[i]["n_HeII"]
    #F_HeIII = data[i]["n_HeIII"]
    N_e = SPHmass_cgs*F_e/mH
    N_HI = SPHmass_cgs*F_HI/mH
    #N_HII = SPHmass_cgs*F_HII/mH
    #N_DI = SPHmass_cgs*F_DI/mH
    #N_DII = SPHmass_cgs*F_DII/mH
    #N_H2I = SPHmass_cgs*F_H2I/mH
    #N_H2II = SPHmass_cgs*F_H2II/mH
    #N_HeI = SPHmass_cgs*F_HeI/(4*mH)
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
   # NHeI = np.histogram(data[i]["sphlogr"], bins=Xbins,
   #                   weights=N_HeI)[0]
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
    profile[i]["mNFW_ne"] = Modified_NFW(np.power(10, Xpoints), HaloRV[i][0], 1e10*HaloMV[i][0])/mH*Mu_e/Mu_H*MsunTog/(MpcTocm)**3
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
pattern = r'L(\d+)N(\d+)(_?\w+)?'


for i in range(len(snapfile)):
    split_path = snapfile[i][0].split("Data")

    suffixes = re.search(pattern, snapfile[i][0])[0]

    match = re.match(pattern, suffixes)
    if match:
        l_number = match.group(1)
        n_number = match.group(2)
        additional = match.group(3) if match.group(3) else ""
        print(f"Matched: {suffixes}, L number: {l_number}, N number: {n_number}, Additional: {additional}")
    else:
        print(f"Did not match: {suffixes}")
    Box_Len = l_number
    Box_num.append(Box_Len)
    #if suffixes:
    #    suffixes = "_" + suffixes.group(1)
    file_num = (snapfile[i][0].split("snapshot_")[-1])
    new_path = os.path.join(split_path[0], result_dir)
    # 判断目录是否存在
    if not os.path.exists(new_path):
        # 创建目录
        os.makedirs(new_path)
    Halo_name = "halo_{}_{}{}_with_stellar.h5".format(Box_Len, file_num, additional)
    data_name = "data_{}_{}{}_with_stellar.h5".format(Box_Len, file_num, additional)
    Halo_path = os.path.join(new_path, Halo_name)
    Data_path = os.path.join(new_path, data_name)
    Halo_filename.append(Halo_path)
    Data_filename.append(Data_path)

# 尝试创建HDF5文件并将数据写入Halo_file
for i in range(len(snapfile)):
    if os.path.exists(Halo_filename[i]):
        os.remove(Halo_filename[i])
    with h5py.File(Halo_filename[i], "w") as hf:
        hf.attrs['HubbleParam'] = h
        hf.attrs['Time'] = a
        print(f"stored h and a:{h}, {a}")
        print(Halo_filename[i])
        sys.stdout.flush()
        hf.create_dataset("Halomass", data=HaloMass[i])
        hf.create_dataset("HaloRV", data=HaloRV[i])
        hf.create_dataset("HaloMV", data=HaloMV[i])
        hf.create_dataset("HaloRV_mean", data=HaloRV_mean[i])
        hf.create_dataset("HaloMV_mean", data=HaloMV_mean[i])
        hf.create_dataset("mfunc_tinker08", data=mfunc_tinker08[i])
        hf.create_dataset("mfunc_press74", data=mfunc_press74[i])
print("finish Halo storing")
sys.stdout.flush()
# 尝试创建HDF5文件并将数据写入Data_file
for i in range(len(snapfile)):
    if os.path.exists(Data_filename[i]):
        os.remove(Data_filename[i])
    # 保存data中的所有内容到HDF5文件
    with h5py.File(Data_filename[i], "w") as hf:
        hf.attrs['HubbleParam'] = h
        hf.attrs['Time'] = a
        #for k, d in enumerate(data):
        print(f"data_len: {len(data[i]['sphpos'])}")
        sys.stdout.flush()
        group_name = f"data"
        if group_name in hf:
            # 删除已经存在的组
            del hf[group_name]
        group = hf.create_group(group_name)
        for key, value in data[i].items():
            if isinstance(value, np.ndarray):
                group.create_dataset(key, data=value)
            else:
                group[key] = value
print("finish data storing")
sys.stdout.flush()