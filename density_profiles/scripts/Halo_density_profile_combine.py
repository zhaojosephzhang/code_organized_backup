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
    ["/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/snapshot_100", "/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/groups_100/sub_100"],
    ["/sqfs/work/hp230089/z6b340/Data/L500N1024/snapshot_024/snapshot_024", "/sqfs/work/hp230089/z6b340/Data/L500N1024/snapshot_024/groups_024/sub_024"]
    ]
# set alias name
alias_snap = {
    "rho": "PartType0/Density",
    #"u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates",
    "dmpos": "PartType1/Coordinates",
    "starpos": "PartType4/Coordinates",
    "smoothlen": "PartType0/SmoothingLength"
}

alias_frac = {    
    "n_HI": "PartType0/HI",
    #"n_HII": "PartType0/HII",
    "n_e": "PartType0/ElectronAbundance",
    "n_HeI": "PartType0/HeI",
    #"n_HeII": "PartType0/HeII",
    #"n_HeIII": "PartType0/HeIII",
    #"n_DI": "PartType0/DI",
    #"n_DII": "PartType0/DII",
    #"n_H2I": "PartType0/H2I",
    #"n_H2II": "PartType0/H2II"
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
    #Boxsize = f["Header"].attrs["BoxSize"]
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
for i in range(len(snapfile)):
    split_path = snapfile[i][0].split("Data")
    Box_Len = (snapfile[i][0].split("Data/L")[1][:3])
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
        i), label="{} Mpc, gas ($M_H$ ={:.2f}$\\times$10$^{{{}}}$ $\mathrm{{M_{{\odot}}}}$)".format(Box_num[i], 1e10*HaloMass[i][0]/ (10 ** exponent), exponent))#"{}, gas".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["dmrho"], linestyle="dashed", color=cmap(
        i), label="{} Mpc, dark matter".format(Box_num[i]))#"{}, dark matter".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["starrho"], linestyle="dotted", color=cmap(
        i), label="{} Mpc, star".format(Box_num[i]))#"{}, dark matter".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"$\rho$ [M$_\odot$ Mpc$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("density.png", bbox_inches="tight")
plt.close()





#del HaloMass, mfunc_tinker08, mfunc_press74
# plot temperature profile
#plt.figure(facecolor="white")
#cmap = plt.get_cmap("tab10")
#for i in range(len(snapfile)):
#    plt.plot(Xpoints, profile[i]["temperature"],
#             color=cmap(i), label="{} Mpc, temperature".format(Box_num[i]))#"{}".format(snapfile[i][0]))
#plt.yscale("log")
#plt.xlabel(r"log$_{10}$ r [Mpc]")
#plt.ylabel(r"T [K]")
#plt.legend()
#plt.show()
#plt.savefig("temperature.png", bbox_inches="tight")
#plt.close()
# plot pressure profile
#plt.figure(facecolor="white")
#cmap = plt.get_cmap("tab10")
#for i in range(len(snapfile)):
#    plt.plot(Xpoints, profile[i]["pressure"], color=cmap(
#        i), label="{} Mpc, pressure".format(Box_num[i]))#"{}".format(snapfile[i][0]))
#plt.yscale("log")
#plt.xlabel(r"log$_{10}$ r [Mpc]")
#plt.ylabel(r"P [M$_\odot$ km$^2$ s$^{-2}$ Mpc$^{-3}$]")
#plt.legend()
#plt.show()
#plt.savefig("pressure.png", bbox_inches="tight")
#plt.close()
# plot entropy profile
#plt.figure(facecolor="white")
#cmap = plt.get_cmap("tab10")
#for i in range(len(snapfile)):
#    plt.plot(Xpoints, profile[i]["entropy"], color=cmap(
#        i), label="{} Mpc, entropy".format(Box_num[i]))#"{}".format(snapfile[i][0]))
#plt.yscale("log")
#plt.xlabel(r"log$_{10}$ r [Mpc]")
#plt.ylabel(r"S [(10$^{10}$ M$_\odot$ Mpc$^{-3}$)$^{-2/3}$ km$^2$ s$^{-2}$]")
#plt.legend()
#plt.show()
#plt.savefig("entropy.png", bbox_inches="tight")
#plt.close()

# plot temperature profile
#plt.figure(facecolor="white")
#cmap = plt.get_cmap("tab10")
#for i in range(len(snapfile)):
#    plt.plot(profile[i]["temperature"], profile[i]["sphrho"], color=cmap(
#        i), label="{} Mpc".format(Box_num[i]))
#plt.xscale("log")
#plt.yscale("log")
#plt.xlabel(r"T [K]")
#plt.ylabel(r"$\rho$ [M$_\odot$ Mpc$^{-3}$]")
#plt.legend()
#plt.show()
#plt.savefig("temperature_density.png", bbox_inches="tight")
#plt.close()

# plot ionization fraction profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["Ionization"], color=cmap(
        i), label="{} Mpc".format(Box_num[i]))
    plt.plot(Xpoints, profile[i]["NFW_ne"], color=cmap(
        i), linestyle = "dashed", label="{} Mpc, NFW".format(Box_num[i]))#"{}, gas".format(snapfile[i][0]))
    #plt.plot(Xpoints, profile[i]["ionization1"], color=cmap(
        #i), label="{}".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["mNFW_ne"], color=cmap(
        i), linestyle = "dotted", label="{} Mpc, mNFW".format(Box_num[i]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("Ionization.png", bbox_inches="tight")
plt.close()

plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")

for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["sphne"], color=cmap(i), label="{} Mpc, Gas".format(Box_num[i]))
    plt.plot(Xpoints, profile[i]["dmne"], color=cmap(i), linestyle="dashdot", label="{} Mpc, DM".format(Box_num[i])) # 如果你还想绘制暗物质的密度（通常是0或非常接近0）
    # plt.plot(Xpoints, profile[i]["starne"], color=cmap(i), linestyle="dotted", label="{} Mpc, Star".format(Box_num[i])) # 如果你还想绘制恒星的密度（通常是0或非常接近0）
    plt.plot(Xpoints, profile[i]["NFW_ne"], color=cmap(
        i), linestyle = "dashed", label="{} Mpc, NFW".format(Box_num[i]))#"{}, gas".format(snapfile[i][0]))
    #plt.plot(Xpoints, profile[i]["ionization1"], color=cmap(
        #i), label="{}".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["mNFW_ne"], color=cmap(
        i), linestyle = "dotted", label="{} Mpc, mNFW".format(Box_num[i]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("Electron_Density.png", bbox_inches="tight")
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
sys.stdout.flush()
normalized_r = np.zeros_like(halo_coords)
for i in range(len(snapfile)):
    for j in range(4):
        # gas mass in shell
        mshell = np.histogram(halo_coords[i][j]["sphlogr"], bins=Xbins,
                              weights=1e10 * data[i]["sphmass"])[0]
        # volume of shell
        vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
        vshell = (np.roll(vshell, -1) - vshell)[0:-1]
        profile[i]["sphrho_{}".format(j)] = mshell / vshell
        #dm mass in shell
        mshell = np.histogram(halo_coords[i][j]["dmlogr"], bins=Xbins,
                              weights=1e10 * data[i]["dmmass"])[0]
        # volume of shell
        vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
        vshell = (np.roll(vshell, -1) - vshell)[0:-1]
        profile[i]["dmrho_{}".format(j)] = mshell / vshell
        #star mass in shell
        mshell = np.histogram(halo_coords[i][j]["starlogr"], bins=Xbins,
                              weights=1e10 * data[i]["starmass"])[0]
        # volume of shell
        vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
        vshell = (np.roll(vshell, -1) - vshell)[0:-1]
        profile[i]["starrho_{}".format(j)] = mshell / vshell
        profile[i]["NFW_{}".format(j)] = NFW(np.power(10, Xpoints), HaloRV[i][j],1e10*HaloMV[i][0])/mH*Mu_e/Mu_H*MsunTog/(MpcTocm)**3
        profile[i]["mNFW_{}".format(j)] = Modified_NFW(np.power(10, Xpoints), HaloRV[i][j], 1e10*HaloMV[i][0])/mH*Mu_e/Mu_H*MsunTog/(MpcTocm)**3
        # Compute electron number density for SPH, DM, and Stars
        profile[i]["sphne_{}".format(j)] = Mu_e * profile[i]["sphrho_{}".format(j)] / (mH * Mu_H)*MsunTog/(MpcTocm)**3
        profile[i]["dmne_{}".format(j)] = Mu_e * profile[i]["dmrho_{}".format(j)] / (mH * Mu_H)*MsunTog/(MpcTocm)**3
        profile[i]["starne_{}".format(j)] = Mu_e * profile[i]["starrho_{}".format(j)] / (mH * Mu_H)*MsunTog/(MpcTocm)**3
    
        # Plotting
        #plt.figure(facecolor="white")
        #cmap = plt.get_cmap("tab10")

        normalized_r = np.power(10, Xpoints) / HaloRV[i][j]
        #plt.plot(Xpoints, profile[i]["NFW_{}".format(j)], color=cmap(1), linestyle="dashed", label=f"NFW {Box_num[i]} Mpc")
        #plt.plot(Xpoints, profile[i]["mNFW_{}".format(j)], color=cmap(2), linestyle="dotted", label=f"mNFW {Box_num[i]} Mpc")
        #plt.plot(Xpoints, profile[i]["sphne_{}".format(j)], color=cmap(0), label=f"Gas {Box_num[i]} Mpc")
        #plt.plot(Xpoints, profile[i]["dmne_{}".format(j)], color=cmap(1), label=f"DM {Box_num[i]} Mpc") 
        #plt.plot(Xpoints, profile[i]["starne_{}".format(j)], color=cmap(2), label=f"Stars {Box_num[i]} Mpc")

        #plt.yscale("log")
        #plt.xscale("log")
        #plt.xlabel(r"log$_{10}$ r [Mpc]")
        #plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
        #plt.title(f'Halo {j} from snapshot {snapfile[i]}') 
        #plt.legend()
        #plt.savefig(f"NeDensity_Halo_{j}_Snapshot_{i}_No_RV.png", bbox_inches="tight")
        #plt.close()

del data
print("Plotting N-R2")
sys.stdout.flush()
for j in range(4):  # 开始遍历j
    plt.figure(facecolor="white")  # 为j创建一个新的图
    cmap = plt.get_cmap("tab10")
    
    legend_handles = []  # 用于存放图例的句柄
    
    for i in range(len(snapfile)):  # 开始遍历i
        # ... [你的数据处理代码] ...

        normalized_r = np.power(10, Xpoints) / HaloRV[i][j]
        
        # 根据i值为每条曲线选择不同的颜色
        color = cmap(i % 10)  # 为了在有10个以上的snapfile时能够循环使用10种颜色
        
        plt.plot(Xpoints, profile[i]["NFW_{}".format(j)], color=color, linestyle="dashed", label=f"NFW - {Box_num[i]} Mpc")
        plt.plot(Xpoints, profile[i]["mNFW_{}".format(j)], color=color, linestyle="dotted", label=f"mNFW - {Box_num[i]} Mpc")
        plt.plot(Xpoints, profile[i]["sphne_{}".format(j)], color=color, linestyle="solid", label=f"Gas - {Box_num[i]} Mpc")
        #plt.plot(Xpoints, profile[i]["starne_{}".format(j)], color=color, linestyle="dashdot", label=f"Stars - {Box_num[i]} Mpc")
        M_odot = r" $M_{\odot}$"
        # 创建一个与Box_num和HaloMV关联的图例句柄
        halo_mass_label = f"Halo Mass ({Box_num[i]} Mpc): {HaloMV[i][j]*1e10:.2e}{M_odot}"
        legend_handles.append(plt.Line2D([0], [0], color=color, label=halo_mass_label))

    # 其他绘图设置
    halo_masses = ", ".join([f"{Box_num[i]}: {HaloMV[i][j]*1e10:.2e} {M_odot}" for i in range(len(snapfile))])
    plt.yscale("log")
    plt.xlabel(r"log$_{10}$ r [Mpc]")
    plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
    plt.title(f'Halo {j} Masses: {halo_masses}') 
    plt.legend(loc='lower left', fontsize='small')
    plt.savefig(f"NeDensity_Halo_{j}_Combined_B.png", bbox_inches="tight", dpi = 400)
    plt.show()
    plt.close()

print("Plotting N-R/RV")
for j in range(4):  # 开始遍历j
    plt.figure(facecolor="white")  # 为j创建一个新的图
    cmap = plt.get_cmap("tab10")
    
    legend_handles = []  # 用于存放图例的句柄
    
    for i in range(len(snapfile)):  # 开始遍历i
        # ... [你的数据处理代码] ...

        normalized_r = np.power(10, Xpoints) / HaloRV[i][j]
        
        # 根据i值为每条曲线选择不同的颜色
        color = cmap(i % 10)  # 为了在有10个以上的snapfile时能够循环使用10种颜色
        
        plt.plot(normalized_r, profile[i]["NFW_{}".format(j)], color=color, linestyle="dashed", label=f"NFW - {Box_num[i]} Mpc")
        plt.plot(normalized_r, profile[i]["mNFW_{}".format(j)], color=color, linestyle="dotted", label=f"mNFW - {Box_num[i]} Mpc")
        plt.plot(normalized_r, profile[i]["sphne_{}".format(j)], color=color, linestyle="solid", label=f"Gas - {Box_num[i]} Mpc")
        #plt.plot(Xpoints, profile[i]["starne_{}".format(j)], color=color, linestyle="dashdot", label=f"Stars - {Box_num[i]} Mpc")
        M_odot = r" $M_{\odot}$"
        # 创建一个与Box_num和HaloMV关联的图例句柄
        halo_mass_label = f"Halo Mass ({Box_num[i]} Mpc): {HaloMV[i][j]*1e10:.2e}{M_odot}"
        legend_handles.append(plt.Line2D([0], [0], color=color, label=halo_mass_label))

    # 其他绘图设置
    halo_masses = ", ".join([f"{Box_num[i]}: {HaloMV[i][j]*1e10:.2e} {M_odot}" for i in range(len(snapfile))])
    plt.yscale("log")
    plt.xscale("log")
    plt.xlabel(r"$r/r_{vir}$")
    plt.ylabel(r"log$_{10} n_e$ [cm$^{-3}$]")
    plt.title(f'Halo {j} Masses: {halo_masses}') 
    plt.legend(loc='lower left', fontsize='small')
    plt.savefig(f"NeDensity_Halo_{j}_Combined_RV_B.png", bbox_inches="tight", dpi = 400)
    plt.show()
    plt.close()

print("Finish the plotting work")
sys.stdout.flush()
#ddd = create_grid_indices(data[0], [1000/4,1000/4,1000/4], 1000)

Boxsize = [100, 500]
def process_halo_block(start, end, data_entry, HaloRV, HaloMV, Lbox, Grid_idx, grid_size):
    profiles_block = {} 
    Data_local_idx = {} 
    halo_coords = {}
    particle_type = ['sphpos', 'dmpos', 'starpos']
    # 找到每个Halo附近的粒子
    for j in range(start, end):
        if j < len(data_entry["halopos"]):  # 确保不超出halopos的长度
            halo_center = data_entry["halopos"][j]*h
            search_grid_indices = get_nearby_grid_indices(halo_center, grid_size, Lbox)
            for particle in particle_type:
                Data_local_idx[particle] = [Grid_idx[particle][m] for m in search_grid_indices]
                Data_local_idx[particle]  = [item for sublist in Data_local_idx[particle] for item in sublist]
            sphpos_local = data_entry["sphpos"][Data_local_idx["sphpos"]]*h
            dmpos_local = data_entry["dmpos"][Data_local_idx["dmpos"]]*h
            starpos_local = data_entry["starpos"][Data_local_idx["starpos"]]*h
            idx_sph, dist_sph = find_particles_within_RV(sphpos_local, halo_center, 5.0 * HaloRV[j], Lbox)
            idx_DM, dist_DM = find_particles_within_RV(dmpos_local, halo_center, 5.0 * HaloRV[j], Lbox)
            idx_star, dist_star = find_particles_within_RV(starpos_local, halo_center, 5.0 * HaloRV[j],Lbox)
            sphmass_near = data_entry["sphmass"][idx_sph]
            dmmass_near = data_entry["dmmass"][idx_DM]
            starmass_near = data_entry["starmass"][idx_star]

            halo_coords[j] = {
                "sphlogr": np.log10(dist_sph),
                "dmlogr": np.log10(dist_DM),
                "starlogr": np.log10(dist_star)
            }
            # Density profile calculation
            mshell_sph = np.histogram(halo_coords[j]["sphlogr"], bins=Xbins, weights=1e10 * sphmass_near)[0]
            mshell_dm = np.histogram(halo_coords[j]["dmlogr"], bins=Xbins, weights=1e10 * dmmass_near)[0]
            mshell_star = np.histogram(halo_coords[j]["starlogr"], bins=Xbins, weights=1e10 * starmass_near)[0]
            vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
            vshell = (np.roll(vshell, -1) - vshell)[0:-1]
            # Calculate density profiles for SPH, DM, and Stars
            profiles_block[j] = {
                "sphrho": mshell_sph / vshell,
                "dmrho": mshell_dm / vshell,
                "starrho": mshell_star / vshell,
                "NFW": NFW(np.power(10, Xbins[:-1]), HaloRV[j], HaloMV[j]),
                "Modified_NFW": Modified_NFW(np.power(10, Xbins[:-1]), HaloRV[j], HaloMV[j])}
           #for particle_type in ["sph", "dm", "star"]:
                #mshell = np.histogram(halo_coords[particle_type+"logr"], bins=Xbins, weights=1e10 * data[i][particle_type+"mass"])[0]
                #vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
                #vshell = (np.roll(vshell, -1) - vshell)[0:-1]
                #profiles_block[i][particle_type+"rho_"+str(j)] = mshell / vshell
            #print("profiles_block[j][sphrho]:", profiles_block[j]["sphrho"])
            #print("profiles_block[j][Modified_NFW]:", profiles_block[j]["Modified_NFW"])
            #sys.stdout.flush()
    return profiles_block

    # 每块处理的halo数量

# 选择一个文件名作为例子
filename = Data_filename[0]

# 读取HDF5文件
with h5py.File(filename, "r") as hf:
    # 读取data组的内容
    data_group = hf["data"]
    
    # 初始化一个空字典来保存读取的数据
    data_content = {}
    
    for key in data_group.keys():
        # 检查是否是数据集
        if isinstance(data_group[key], h5py.Dataset):
            data_content[key] = np.array(data_group[key])
        else:
            data_content[key] = data_group[key].value

print(data_content)

total_snapfiles = len(data)
total_halos = sum([len(data[i]["halopos"]) for i in range(total_snapfiles)])
processed_halos = 0
start_time = time.time()
block_size = 10

# 对halos进行分块处理
all_profiles = {}
Grid_indices = {} 
Grid_size = []
for i in range(len(data)):
    Grid_size.append([Boxsize[i]/4,Boxsize[i]/4,Boxsize[i]/4])
    Grid_indices[i] = create_grid_indices(data[i], Grid_size[i], Boxsize[i])
for i in range(len(data)):
    
    #Grid_indices[i] = create_grid_indices(data[i], Grid_size[i], Boxsize[i])
    all_profiles.setdefault(i, {}) 
    for block_start in range(0, len(data[i]["halopos"]), block_size):
        block_end = min(block_start + block_size, len(data[i]["halopos"]))        
        block_profiles = process_halo_block(block_start, block_end, data[i], HaloRV[i], HaloMV[i], Boxsize[i], Grid_indices[i],Grid_size[i])

        for j in range(block_start, block_end):
            
            all_profiles[i][j] = block_profiles[j]
            processed_halos += 1
        if processed_halos%block_size == 0:
            elapsed_time = time.time() - start_time
            average_time_per_halo = elapsed_time / processed_halos
            remaining_time = (total_halos - processed_halos) * average_time_per_halo

            hours, remainder = divmod(remaining_time, 3600)
            minutes, seconds = divmod(remainder, 60)
            print(f"Processed snapfile {i+1}/{total_snapfiles}, halo {j+1}/{len(data[i]['halopos'])}. Estimated remaining time: {hours:.0f} hours {minutes:.0f} minutes {seconds:.2f} seconds.")
            print(all_profiles[i][j]["sphrho"])
            sys.stdout.flush()
# 创建HDF5文件
with h5py.File('all_profiles.h5', 'w') as hdf5_file:
    for i, profiles in all_profiles.items():
        group = hdf5_file.create_group(f'snapfile_{i}')
        for j, profile in profiles.items():
            subgroup = group.create_group(f'halo_{j}')
            for key, value in profile.items():
                subgroup[key] = value
print("Data_Storing finished")
