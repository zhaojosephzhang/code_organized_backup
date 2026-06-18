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
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24
MsunTog = 1.988*10**33
# 宇宙学参数
Omega_m = 0.31  # 物质密度参数
Omega_Lambda = 0.69  # 暗能量密度参数
H_0 = 67.66  # 哈勃常数，单位为 km/s/Mpc
c = 299792.458  # 光速，单位为 km/s
from astropy.cosmology import Planck15 as cosmo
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


    snapfile = [["/root/jupyter_notebook/user_work/Data/Zoom_in/halo1858/snapshot_188","/root/jupyter_notebook/user_work/Data/Zoom_in/halo1858/fof_subhalo_tab_188"],
           ["/root/jupyter_notebook/user_work/Data/Zoom_in/halo2612/snapshot_188","/root/jupyter_notebook/user_work/Data/Zoom_in/halo2612/fof_subhalo_tab_188"]]
# set alias name
Haloname = ["halo1858", "halo2612"]
alias_snap = {
    "rho": "PartType0/Density",
    "u": "PartType0/InternalEnergy",
    "sphpos": "PartType0/Coordinates",
    "dmpos": "PartType1/Coordinates",
    "starpos": "PartType4/Coordinates",
    "smoothlen": "PartType0/SmoothingLength"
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
    Boxsize = f["Header"].attrs["BoxSize"]
    print("Total number of particles: {}".format(NumPart_Total))
    try:
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    except:
        nfile=1
    SPHlengthtocm = f['Parameters'].attrs["UnitLength_in_cm"]
    try:
        SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
        SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
    except:
        SPHmasstocgs = f['Parameters'].attrs["UnitMass_in_g"]
        SPHdensitytocgs = SPHmasstocgs/SPHlengthtocm**3
    SPHlengthtocm = f['Parameters'].attrs["UnitLength_in_cm"]
    SPHmasstocgs = f['Parameters'].attrs["UnitMass_in_g"]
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
    try:
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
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
#ionization fraction profile

for i in range(len(snapfile)):
    SPHmass_o = data[i]["sphmass"]
    SPHmass_cgs = SPHmass_o*SPHmasstocgs
    F_e = data[i]["n_e"]
    F_HI = data[i]["n_HI"]
    F_HII = data[i]["n_HII"]
    #F_DI = data[i]["n_DI"]
    #F_DII = data[i]["n_DII"]
    #F_H2I = data[i]["n_H2I"]
    #F_H2II = data[i]["n_H2II"]
    F_HeI = data[i]["n_HeI"]
    F_HeII = data[i]["n_HeII"]
    F_HeIII = data[i]["n_HeIII"]
    N_e = SPHmass_cgs*F_e/mH
    N_HI = SPHmass_cgs*F_HI/mH
    N_HII = SPHmass_cgs*F_HII/mH
    #N_DI = SPHmass_cgs*F_DI/mH
    #N_DII = SPHmass_cgs*F_DII/mH
    #N_H2I = SPHmass_cgs*F_H2I/mH
    #N_H2II = SPHmass_cgs*F_H2II/mH
    N_HeI = SPHmass_cgs*F_HeI/(4*mH)
    N_HeII = SPHmass_cgs*F_HeII/(4*mH)
    N_HeIII = SPHmass_cgs*F_HeIII/(4*mH)
    NHII = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights= N_HII)[0]
    NHI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HI)[0]
    Ne = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_e )[0]
   # NDI = np.histogram(data[i]["sphlogr"], bins=Xbins,
   #                   weights=N_DI)[0]
    #NDII = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_DII)[0]
    NHeI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HeI)[0]
    NHeII = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HeII )[0]
    NHeIII = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HeIII)[0] 
    #NH2I = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_H2I)[0]  
   # NH2II = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_H2II)[0]                  
    profile[i]["ionization_H_atom"] = NHI / (NHI+NHII)
    profile[i]["Ne"] = Ne
    profile[i]['NI_e'] = NHII  + NHeII + 2*NHeIII 
# %%
# plot density profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["sphrho"], color=cmap(
        i), label="{}, gas".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["dmrho"], linestyle="dashed", color=cmap(
        i), label="{}, dark matter".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"$\rho$ [M$_\odot$ Mpc$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("density.png", bbox_inches="tight")
plt.close()
# plot temperature profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["temperature"],
             color=cmap(i), label="{}".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"T [K]")
plt.legend()
plt.show()
plt.savefig("temperature.png", bbox_inches="tight")
plt.close()
# plot pressure profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["pressure"], color=cmap(
        i), label="{}".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"P [M$_\odot$ km$^2$ s$^{-2}$ Mpc$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("pressure.png", bbox_inches="tight")
plt.close()
# plot entropy profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["entropy"], color=cmap(
        i), label="{}".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"S [(10$^{10}$ M$_\odot$ Mpc$^{-3}$)$^{-2/3}$ km$^2$ s$^{-2}$]")
plt.legend()
plt.show()
plt.savefig("entropy.png", bbox_inches="tight")
plt.close()

# plot temperature profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(profile[i]["temperature"], profile[i]["sphrho"], color=cmap(
        i), label="{}".format(snapfile[i][0]))
plt.xscale("log")
plt.yscale("log")
plt.xlabel(r"T [K]")
plt.ylabel(r"$\rho$ [M$_\odot$ Mpc$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("temperature_density.png", bbox_inches="tight")
plt.close()
# plot ionization fraction profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["ionization_H_atom"], color=cmap(
        i), label="{}".format(snapfile[i][0]))
    #plt.plot(Xpoints, profile[i]["ionization1"], color=cmap(
        #i), label="{}".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"N$_{\rm HII}$/(N$_{\rm HI}$+N$_{\rm HII}$)")
plt.legend()
plt.show()
plt.savefig("HII_H.png", bbox_inches="tight")
plt.close()

for i in range(len(snapfile)):
    plt.plot(profile[i]["Ne"], profile[i]["NI_e"], color=cmap(
        i), label="{}".format(snapfile[i][0]))
    #plt.plot(Xpoints, profile[i]["ionization1"], color=cmap(
        #i), label="{}".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"N$_{\rm e}$")
plt.ylabel(r"N$_{\rm Ie}$")
plt.legend()
plt.show()
plt.savefig("NIe_Ne.png", bbox_inches="tight")
plt.close()
#make Star coordinate bin
for i in range(len(snapfile)):
    SPHmass_o = data[i]["sphmass"]
    sphX = data[i]["sphX"]*h
    sphY = data[i]["sphY"]*h
    sphZ = data[i]["sphZ"]*h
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

    #made Star coordinate bin
    starX = data[i]["starX"]*h
    starY = data[i]["starY"]*h
    starZ = data[i]["starZ"]*h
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

    SPHMasses, xedges, zedges = histogram2d(sphX, sphZ, bins = [sphX_bins, sphZ_bins], weights = (data[i]["sphmass"]))
    X, Z = np.meshgrid(xedges, zedges)
    hh = plt.pcolormesh(X, Z, SPHMasses, cmap='rainbow')
    plt.xlabel(r"X [Mpc]")
    plt.ylabel(r"Y [Mpc]")
    cb = plt.colorbar(hh)
    cb.set_label('SPH Mass [M$\odot$]')  #设置colorbar的标签字体
    plt.savefig(f"SPHMass-Cordinates_24_{Haloname[i]}.png", bbox_inches="tight")
    plt.show()  
    plt.close()

    StarMasses, xedges, zedges = histogram2d(starX, starZ, bins = [starX_bins, starZ_bins], weights = (data[i]["starmass"]))

    X, Z = np.meshgrid(xedges, zedges)
    plt.pcolormesh(X, Z, StarMasses, cmap='rainbow')
    plt.xlabel(r"X [Mpc]")
    plt.ylabel(r"Y [Mpc]")
    hh = plt.pcolormesh(X, Z, StarMasses, cmap='rainbow')
    cb = plt.colorbar(hh)
    cb.set_label('Star Mass [M$\odot$]')#设置colorbar的标签字体
    plt.savefig(f"StarMass-Cordinates_24_{Haloname[i]}.png", bbox_inches="tight")
    plt.show()  
    plt.close()