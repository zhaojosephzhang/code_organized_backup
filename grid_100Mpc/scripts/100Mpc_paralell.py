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
import concurrent
##################################
me = 9.1*10**-28
mH = 1.67*10**-24
solartog = 2.0*10**33
MpcTocm = 3.08567758*10**24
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



######################L500N1024#################
# sim name, snapshot file, FoF file.
snapfile = [["/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/snapshot_100", "/sqfs/work/hp230089/z6b340/Data/L100N512/snapshot_100/groups_100/sub_100"]]
# set alias name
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
    "n_e": "PartType0/ElectronAbundance",
    "n_He": "PartType0/HeI",
    "n_HeI": "PartType0/HeI",
    "n_HeII": "PartType0/HeII",
    "n_HeIII": "PartType0/HeIII",
    #"n_DI": "PartType0/DI",
    #"n_DII": "PartType0/DII",
    #"n_H2I": "PartType0/H2I",
    #"n_H2II": "PartType0/H2II"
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
    "subhalolen" : "Subhalo/SubhaloLen"
    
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

for i in range(len(snapfile)):
    print("\nstart reading data of {}...".format(snapfile[i][0]))
    # load header
    print("\nstart reading data of {}...".format(snapfile[i][0]))
    sys.stdout.flush()
    try:
        fname = "{}.hdf5".format(snapfile[i][0])
        f = h5py.File(fname, "r")
    except:
        fname = "{}.0.hdf5".format(snapfile[i][0])
        f = h5py.File(fname, "r")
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
    Boxsize = f["Header"].attrs["BoxSize"]
    print("Total number of particles: {}".format(NumPart_Total))
    nfile = f["Header"].attrs["NumFilesPerSnapshot"]
    SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
    SPHmasstocgs = f['Units'].attrs["UnitMass_in_g"]
    f.close()
     # load particle data
    def process_data(file_info):
        # Unpack file_info
        j, fname, alias_snap, alias_frac, alias_T, alias_mass, alias_fof, alias_subfind, a_scaling, h_scaling = file_info
        f = h5py.File(fname, "r")
        NumPart_ThisFile = f["Header"].attrs["NumPart_ThisFile"]
        print("\nreading {}th file.".format(j))
        print("Number of particles in this file: {}".format(NumPart_ThisFile))
        for key in alias_snap.keys():
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_snap[key]].attrs["a_scaling"], f[alias_snap[key]].attrs["h_scaling"]))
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
                    array *= a**float(a_scaling[key])
                    array *= h**float(h_scaling[key])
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
            array = np.array(f["{}".format(alias_T[key])])
            data[i][key] = np.append(data[i][key], array)
            del array
        for key in alias_mass.keys():
            print(
                "loading {}.\n\tmultipling by a^0 h^-1 to get physical value".format(key))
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
        return data[i]
        f.close()
    def process_data2(file_info):
        j, fname, alias_snap, alias_frac, alias_T, alias_mass, alias_fof, alias_subfind, a_scaling, h_scaling = file_info
        f = h5py.File(fname, "r")
        for key in alias_fof.keys():
            try:
                print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_fof[key]].attrs["a_scaling"], f[alias_fof[key]].attrs["h_scaling"]))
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
                    array *= a**float(a_scaling[key])
                    array *= h**float(h_scaling[key])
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
                    array *= a**float(a_scaling[key])
                    array *= h**float(h_scaling[key])
            if len(np.shape(array)) == 1:
                # scalar value
                data[i][key] = np.append(data[i][key], array)
            else:
                # vector value
                data[i][key] = np.vstack((data[i][key], array))
            del array
        f.close()
        return data[i]
        

    def main():
        # Your existing code...
        # snapfile = ... (Your data file information here)

        # Create a list of arguments for process_data function
        file_info_list = []
        try:
            fname = "{}.hdf5".format(snapfile[i][0])
            f = h5py.File(fname, "r")
        except:
            fname = "{}.0.hdf5".format(snapfile[i][0])
            f = h5py.File(fname, "r")
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
        f.close()
        for j in range(nfile):
            if nfile == 1:
                fname = "{}.hdf5".format(snapfile[i][0])
            else:
                fname = "{}.{}.hdf5".format(snapfile[i][0], j)
            #if nfile == 1:
             #   fname = "{}.hdf5".format(snapfile[i][0])
            #else:
             #   fname = "{}.{}.hdf5".format(snapfile[i][0], j)
            # Populate file_info with necessary data
            file_info = (j, fname, alias_snap, alias_frac, alias_T, alias_mass, alias_fof, alias_subfind, a_scaling, h_scaling)
            file_info_list.append(file_info)
        # Use ProcessPoolExecutor for parallel processing
        with concurrent.futures.ProcessPoolExecutor(max_workers=64) as executor:
            # Submit tasks and gather results
            futures = [executor.submit(process_data, file_info) for file_info in file_info_list]

            # Wait for all tasks to complete
            concurrent.futures.wait(futures)

            # Get the results from completed tasks
            for j, future in enumerate(futures):
                data[i] = future.result()
        #################Halo mass##############
        file_info_list2 = []
        if nfile == 1:
            fname = "{}.hdf5".format(snapfile[i][1])
            f = h5py.File(fname, "r")
        else:
            fname = "{}.{}.hdf5".format(snapfile[i][1], j)
            f = h5py.File(fname, "r")
        print("current file = ", snapfile[i][1])
        nfile = f["Header"].attrs["NumFilesPerSnapshot"]
        for j in range(nfile):
            file_info2 = (j, fname, alias_snap, alias_frac, alias_T, alias_mass, alias_fof, alias_subfind, a_scaling, h_scaling)
            file_info_list2.append(file_info)
            f.close()
            with concurrent.futures.ProcessPoolExecutor(max_workers=64) as executor:
                # Submit tasks and gather results
                futures = [executor.submit(process_data2, file_info2) for file_info2 in file_info_list2]

                # Wait for all tasks to complet
                concurrent.futures.wait(futures)

                # Get the results from completed tasks
                for j, future in enumerate(futures):
                    data[i] = future.result()

    if __name__ == "__main__":
        main()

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
        = (data[i]["dmpos"].T[0] - data[i]["halopos"][0][0])**2 \
        + (data[i]["dmpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["dmpos"].T[2] - data[i]["halopos"][0][2])**2
    data[i]["dmlogr"] = np.log10(np.sqrt(r2))
    r2 \
        = (data[i]["starpos"].T[0] - data[i]["halopos"][0][0])**2 \
        + (data[i]["starpos"].T[1] - data[i]["halopos"][0][1])**2\
        + (data[i]["starpos"].T[2] - data[i]["halopos"][0][1])**2
    data[i]["starlogr"] = np.log10(np.sqrt(r2))
    data[i]["starX"] = data[i]["starpos"].T[0] 
    data[i]["starY"] = data[i]["starpos"].T[1] 
    data[i]["starZ"] = data[i]["starpos"].T[2] 


# initialize profile dictionary
profile = [{} for i in range(len(snapfile))]
# density profile
for i in range(len(snapfile)):
    # Gas mass in shell
    mshell = np.histogram(data[i]["sphlogr"], bins=Xbins,
                          weights=1e10 * data[i]["sphmass"])[0]
    # volume of shell
    vshell = 4/3 * np.pi * (np.power(10, Xbins))**3
    vshell = (np.roll(vshell, -1) - vshell)[0:-1]
    profile[i]["sphrho"] = mshell / vshell
    # DM mass in shell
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
for i in range(len(snapfile)):
    NHII = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights= N_HII)[0]
    NHI = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_HI)[0]
    Ne = np.histogram(data[i]["sphlogr"], bins=Xbins,
                      weights=N_e )[0]
    #NDI = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_DI)[0]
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
    #NH2II = np.histogram(data[i]["sphlogr"], bins=Xbins,
    #                  weights=N_H2II)[0]                  
    profile[i]["ionization_H_atom"] = NHI / (NHI+NHII)
    profile[i]["Ne"] = Ne
    profile[i]['NI_e'] = NHII + NHeII + 2*NHeIII
# %%


print("start data storing")
# 假设data和Halomass是你的NumPy数组变量
data = np.array(data)
Halomass = np.array(Halomass)

# 指定保存的HDF5文件名
filename1 = "halomass_100.h5"

# 创建HDF5文件并将数据写入
with h5py.File(filename1, "w") as hf:
    hf.create_dataset("Halomass", data=Halomass)
    hf.create_dataset("mfunc_tinker08", data=mfunc_tinker08)
    hf.create_dataset("mfunc_press74 ", data=mfunc_press74)


filename1 = "data_100.h5"
with h5py.File(filename1, "w") as hf:
    hf.create_dataset(data=data)



rint("start plotting")
# plot density profile
plt.figure(facecolor="white")
cmap = plt.get_cmap("tab10")
for i in range(len(snapfile)):
    plt.plot(Xpoints, profile[i]["sphrho"], color=cmap(
        i), label="{}, gas".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["dmrho"], linestyle="dashed", color=cmap(
        i), label="{}, dark matter".format(snapfile[i][0]))
    plt.plot(Xpoints, profile[i]["starrho"], linestyle="dotted", color=cmap(
        i), label="{}, dark matter".format(snapfile[i][0]))
plt.yscale("log")
plt.xlabel(r"log$_{10}$ r [Mpc]")
plt.ylabel(r"$\rho$ [M$_\odot$ Mpc$^{-3}$]")
plt.legend()
plt.show()
plt.savefig("density_100_P.png", bbox_inches="tight")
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
plt.savefig("temperature_100_P.png", bbox_inches="tight")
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
plt.savefig("pressure_100_P.png", bbox_inches="tight")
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
plt.savefig("entropy_100_P.png", bbox_inches="tight")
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
plt.savefig("temperature_density_100_P.png", bbox_inches="tight")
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
plt.savefig("HII_H_100_P.png", bbox_inches="tight")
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
SPHmass_o = data[0]["sphmass"]
sphX = data[0]["sphX"]*h
sphY = data[0]["sphY"]*h
sphZ = data[0]["sphZ"]*h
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

SPHMasses, xedges, zedges = histogram2d(sphX, sphZ, bins = [sphX_bins, sphZ_bins], weights = (data[0]["sphmass"]))
X, Z = np.meshgrid(xedges, zedges)
hh = plt.pcolormesh(X, Z, SPHMasses, cmap='rainbow')
plt.xlabel(r"X [Mpc]")
plt.ylabel(r"Y [Mpc]")
cb = plt.colorbar(hh)
cb.set_label('SPH Mass [M$\odot$]')  #设置colorbar的标签字体
plt.savefig("SPHMass-Cordinates_100_P.png", bbox_inches="tight")
plt.show()  
plt.close()

StarMasses, xedges, zedges = histogram2d(starX, starZ, bins = [starX_bins, starZ_bins], weights = (data[0]["starmass"]))

X, Z = np.meshgrid(xedges, zedges)
plt.pcolormesh(X, Z, StarMasses, cmap='rainbow')
plt.xlabel(r"X [Mpc]")
plt.ylabel(r"Y [Mpc]")
hh = plt.pcolormesh(X, Z, StarMasses, cmap='rainbow')
cb = plt.colorbar(hh)
cb.set_label('Star Mass [M$\odot$]')#设置colorbar的标签字体
plt.savefig("StarMass-Cordinates_100_P.png", bbox_inches="tight")
plt.show()  
plt.close()

from colossus.cosmology import cosmology
from colossus.lss import mass_function


# 对Halomass数据进行排序并重新排列mfunc_so数据
sorted_indices = np.argsort(HaloMass)
Halomass_sorted = HaloMass[sorted_indices]*1e10

########################data


Halomass_model = np.linspace(Halomass_sorted[0], Halomass_sorted[-1], 1000)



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
plt.savefig('Halomass_Function_100_P', bbox_inches="tight", dpi = 600)