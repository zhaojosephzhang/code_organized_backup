def main():
    try:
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
        import pickle
        from astropy.cosmology import Planck18 as cosmo
        H0 = cosmo.H0
        from astropy.constants import G, c, m_e, m_p
        from mpi4py import MPI
        import subprocess
        import gc
        from scipy.integrate import quad
        from scipy.optimize import root_scalar
        print("import succeed")
        sys.stdout.flush()
        from multiprocessing import Pool, cpu_count
        print("CPU_num", cpu_count())
        sys.stdout.flush()
        #print(H_mass_frac, He_mass_frac)
        f_IGM =  0.65

        warnings.simplefilter('always', RuntimeWarning)
        #########
        me = 9.1*10**-28
        mH = 1.67*10**-24
        solartog = 2.0*10**33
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

        def handle_boundary_conditions(pos, L):
            """
            处理周期性边界条件
            """
            # 检查每个维度是否超出边界
            for i in range(3):
                idx = pos[:, i] < 0
                pos[idx, i] += L[i]
                idx = pos[:, i] >= L[i]
                pos[idx, i] -= L[i]
            return pos
        from scipy.spatial import cKDTree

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
            idx[mask] = idx[mask] + len(pos)
            dist[mask] = crossing_dist[mask]

            return idx, dist


        from scipy.spatial.transform import Rotation
        from math import atan2, degrees
        def rotation_matrix(angle, axis):
            """计算绕着某个坐标轴旋转某个角度的旋转矩阵"""
            sina = np.sin(angle)
            cosa = np.cos(angle)
            if axis == 0:
                # 绕X轴旋转
                R = np.array([[1, 0, 0], [0, cosa, -sina], [0, sina, cosa]])
            elif axis == 1:
                # 绕Y轴旋转
                R = np.array([[cosa, 0, -sina], [0, 1, 0], [sina, 0, cosa]])
            elif axis == 2:
                # 绕Z轴旋转
                R = np.array([[cosa, sina, 0], [-sina, cosa, 0], [0, 0, 1]])
            return R

        def find_los_through_sphere(Halo_c_pos, los_vec, smooth_len):

            center = Halo_c_pos
            
            # 球面半径为平滑长度
            radius = smooth_len
            
            # 存储穿过球面的LOS的索引
            through_indices = []
            
            # 遍历所有LOS
            for i in range(len(los_vec)):
                # 获取当前LOS的方向向量
                direction_vec = los_vec[i]
                
                # 将方向向量单位化
                direction_vec /= np.linalg.norm(direction_vec)
                
                # 沿着LOS的方向向量延长LOS
                # 延长长度应该取一个足够大的值，比如1e10，以确保延长后的LOS一定会穿过球面
                end_point = direction_vec * 1e10
                
                # 判断当前LOS是否与球面有交点
                center = Halo_c_pos
                center_to_origin = center - [0, 0, 0]
                
                # 计算LOS与球的交点
                a = np.dot(direction_vec, direction_vec)
                b = 2 * np.dot(direction_vec, center_to_origin)
                c = np.dot(center_to_origin, center_to_origin) - radius**2
                
                # 计算判别式
                delta = b**2 - 4*a*c
                
                if delta >= 0:
                    # 如果判别式大于等于0，则说明当前LOS穿过了球面
                    through_indices.append(i)
                    
            return through_indices


        def get_mpi_datatype(np_dtype):
            if np_dtype == np.float64:
                return MPI.DOUBLE
            elif np_dtype == np.float32:
                return MPI.FLOAT
            elif np_dtype == np.int32:
                return MPI.INT
            # ... 你可以为其他数据类型继续添加其他条件 ...
            else:
                raise ValueError(f"Unsupported data type: {np_dtype}")

        def get_free_memory():
            try:
                # 调用 free -m 命令，单位为MB
                output = subprocess.check_output(['free', '-m']).decode('utf-8').split('\n')
                # 分析输出，获取可用内存
                memory_info = output[1].split()
                total_memory = int(memory_info[1])
                used_memory = int(memory_info[2])
                free_memory = int(memory_info[3])
                
                return total_memory, used_memory, free_memory
            except:
                return None

        import numpy as np

        # 宇宙学参数
        Omega_m = 0.31  # 物质密度参数
        Omega_Lambda = 0.69  # 暗能量密度参数
        H_0 = 67.66  # 哈勃常数，单位为 km/s/Mpc
        c = 299792.458  # 光速，单位为 km/s

        # 计算共动距离和尺度因子的函数
        def comoving_distance(z):
            integrand = lambda zp: 1.0 / np.sqrt(Omega_m * (1.0+zp)**3 + Omega_Lambda)
            integral, _ = quad(integrand, 0, z)
            return c/H_0 * integral

        def scale_factor(z):
            return 1.0 / (1.0 + z)

        def safe_query_ball_point(kdtree, points, r=0):
            try:
                return kdtree.query_ball_point(points, r=r)
            except IndexError:
                return []
        # 红移范围
        z_arr = np.linspace(0, 2, 101)

        # 计算共动距离和尺度因子
        dC_arr = np.array([comoving_distance(z) for z in z_arr])
        a_arr = np.array([scale_factor(z) for z in z_arr])

        # 打印表格
        print("z\t a\t        dC (Mpc)")
        for i in range(len(z_arr)):
            print("{:.2f}\t{:.6f}\t{:.6f}".format(z_arr[i], a_arr[i], dC_arr[i]))
            # 设置参数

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

        def calc_ne_LC_shifted(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e,f_nHII, f_nHeII,f_nHeIII, mp, Smoothlen):
            ne_LC_shifted_k_i = 0
            ne_LC_Ion_shifted_k_i = 0
            idx_LC, dist_LC = find_particles_within_RV(sphpos, LC_shifted[k][i], h_smooth_max, Lbox)
            for j in range(len(idx_LC)):
                if idx_LC[j] >= len(sphpos):
                    idx_LC[j] = idx_LC[j] - len(sphpos)
                if idx_LC[j] < len(sphpos):
                    idx_LC[j] = idx_LC[j]
                if dist_LC[j] >= Smoothlen[idx_LC[j]]:
                    continue
                else:
                    weight = M6(dist_LC[j]*MpcTocm, 0, Smoothlen[idx_LC[j]]*MpcTocm, 3)
                    ne_LC_shifted_k_i += SPHmass_cgs[idx_LC[j]]*f_e[idx_LC[j]]/mp * weight
                    ne_LC_Ion_shifted_k_i += SPHmass_cgs[idx_LC[j]]*f_nHII[idx_LC[j]] * weight/mp + SPHmass_cgs[idx_LC[j]]*f_nHeII[idx_LC[j]]/mp * weight + SPHmass_cgs[idx_LC[j]]/2*f_nHeIII[idx_LC[j]]/mp * weight
            if (k*n_bins + i)%400 == 0:
                print(f"This is the %d steps for rank {rank}" %(k*n_bins + i))
                end_time = time.time()  # 记录程序结束时间
                run_time = end_time - start_time  # 计算程序运行时间，单位为秒
                print(f"rank {rank}: 程序已运行时间为：{run_time:.2f}秒 " + "\nfor {}".format(snapfile[ii][0]))
                print(f"rank {rank}: 程序剩余时间约为：{((Snap_num*LC_num*n_bins/(k*n_bins + i +1e-30)*run_time-run_time)/3600):.2f}小时"+"\nfor {}".format(snapfile[ii][0]))
                sys.stdout.flush()
            return ne_LC_shifted_k_i, ne_LC_Ion_shifted_k_i

        def calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen):
            ne_LC_shifted_k_i = 0
            idx_LC, dist_LC = find_particles_within_RV(sphpos, LC_shifted[k][i], h_smooth_max, Lbox)
            for j in range(len(idx_LC)):
                if idx_LC[j] >= len(sphpos):
                    idx_LC[j] = idx_LC[j] - len(sphpos)
                if idx_LC[j] < len(sphpos):
                    idx_LC[j] = idx_LC[j]
                if dist_LC[j] >= Smoothlen[idx_LC[j]]:
                    continue
                else:
                    weight = M6(dist_LC[j]*MpcTocm, 0, Smoothlen[idx_LC[j]]*MpcTocm, 3)
                    ne_LC_shifted_k_i += SPHmass_cgs[idx_LC[j]]*f_e[idx_LC[j]]/mp * weight
            if (k*n_bins + i)%2 == 0:
                print(f"This is the ne caculating for rank {rank}")
                sys.stdout.flush()
                print("This is the %d steps" %(k*n_bins + i))
                sys.stdout.flush()
                end_time = time.time()  # 记录程序结束时间
                run_time = end_time - start_time  # 计算程序运行时间，单位为秒
                print(f"rank {rank}: 程序已运行时间为：{run_time:.2f}秒 " + "\nfor {}".format(snapfile[ii][0]))
                print(f"rank {rank}: 程序剩余时间约为：{((Snap_num*LC_num*n_bins/(k*n_bins + i +1e-30)*run_time-run_time)/3600):.2f}小时"+"\nfor {}".format(snapfile[ii][0]))
                sys.stdout.flush()
            return ne_LC_shifted_k_i

        def string_to_number(s):
            return sum([ord(char) for char in s])



        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        # 假设共动距离为5330 Mpc
        dC = 5330

        # 求解红移和尺度因子
        z, a = find_redshift_and_scale_factor(dC)

        # 打印结果
        if rank == 0:
            if z is None:
                print("无法求解红移和尺度因子。")
            else:
                print("共动距离 dC = {:.2f} Mpc 对应的红移为 z = {:.4f}，尺度因子为 a = {:.4f}".format(dC, z, a))
            ###############################L50
            # sim name, snapshot file, FoF file.
        print("Start the data-reading part")
        Data_path = "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/"
        file_N_min = 15
        snapfile = []
        snapshot_dirs = [name for name in os.listdir(Data_path) if re.match(r'snapdir_\d+', name)]
        numbers = [int(re.findall(r'\d+', name)[0]) for name in snapshot_dirs]
        numbers.sort(reverse=True)

        redshifts = []
        prev_redshift = None  # To keep track of the previous redshift

        #for num in numbers:
            #if num >= file_N_min:
                #snap_dir = "snapdir_{:03d}".format(num)
                #snap_file = "snapshot_{:03d}".format(num)
            # full_path = os.path.join(Data_path, snap_dir, snap_file)
            # with h5py.File(full_path + ".0.hdf5", "r") as f:
                    #redshift = f["Header"].attrs["Redshift"]
                # if prev_redshift is None or redshift - prev_redshift >= 0.1:
                #     snapfile.append([full_path])
                #     redshifts.append(redshift)
                #     prev_redshift = redshift  # Update the previous redshift
        for num in numbers:
            if num == file_N_min:
                snap_dir = "snapdir_{:03d}".format(num)
                snap_file = "snapshot_{:03d}".format(num)
                full_path = os.path.join(Data_path, snap_dir, snap_file)
                with h5py.File(full_path + ".0.hdf5", "r") as f:
                    redshift = f["Header"].attrs["Redshift"]
                    if prev_redshift is None or redshift - prev_redshift >= 0.05:
                        snapfile.append([full_path])
                        redshifts.append(redshift)
                        prev_redshift = redshift  # Update the previous redshift

        # Print the obtained snapfile and redshifts
        if rank == 0:
            for path, redshift in zip(snapfile, redshifts):
                print(redshift, path)
                sys.stdout.flush()

        # Find the maximum redshift (zmax)
        z_max = 1.16
        # set alias name
        alias_snap = {
            "rho": "PartType0/Density",
            #"u": "PartType0/InternalEnergy",
            "sphpos": "PartType0/Coordinates",
        #    "dmpos": "PartType1/Coordinates",
        #    "starpos": "PartType4/Coordinates",
            "smoothlen": "PartType0/SmoothingLength"
        }

        alias_frac = {    
            "n_HI": "PartType0/HI",
            #"n_HII": "PartType0/HII",
            #'n_DI': "PartType0/DI",
            #'n_DII': "PartType0/DII",
            "n_e": "PartType0/ElectronAbundance",
        #    "n_HeI": "PartType0/HeI",
        #    "n_HeII": "PartType0/HeII",
        #    "n_HeIII": "PartType0/HeIII",
            #"n_H2I": "PartType0/H2I",
            #"n_H2II": "PartType0/H2II",
            
        }

        alias_T = {
            #"T": "PartType0/Temperature"
        }  

        alias_mass = {
            "sphmass": 0,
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
            "haloMV": "Group/Group_M_Crit200"
        }


        alias_subfind = {
            "subhalopos": "Subhalo//SubhaloPos",
            "subhalomass": "Subhalo/SubhaloMass",
            "subhaloGrNr": "Subhalo/SubhaloGrNr",
            "subhaloparent": "Subhalo/SubhaloParent",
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
        #Xbins = np.linspace(-2, 1, num=20)
        #Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2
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
            #for key in alias_fof.keys():
                #data[i][key] = np.empty((0, 3))
            #for key in alias_subfind.keys():
                #data[i][key] = np.empty((0, 3))


        #data_sub = 
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        snapfile_len = len(snapfile)

        work_size = size - len(data)
        snap_size = len(data)
        is_snap_rank = rank < snap_size
        is_work_rank = rank < work_size
        is_storage_rank = not is_work_rank

        print("worksize:", work_size, "is_work_rank:", is_work_rank, "is_storage_rank",is_storage_rank, "is_snap_size ", is_snap_rank)
        sys.stdout.flush()
        if is_snap_rank:
            base_per_rank = snapfile_len // snap_size
            remainder = snapfile_len % snap_size
            start_idx = rank * base_per_rank + min(rank, remainder)
            end_idx = start_idx + base_per_rank + (1 if rank < remainder else 0)
        else:
            start_idx = end_idx = 0  # 存储进程不读取数据

        if start_idx < snapfile_len:
            print("Rank:", rank, "Start index:", start_idx, "End index:", end_idx)
            sys.stdout.flush()
        for i in range(start_idx, end_idx):
            try:
                # 数据读取代码
            #for i in range(len(snapfile)):     
                print("\nstart reading data of {}...".format(snapfile[i][0]))
                sys.stdout.flush()
                try:
                    fname = "{}.hdf5".format(snapfile[i][0])
                    f = h5py.File(fname, "r")
                except:
                    fname = "{}.0.hdf5".format(snapfile[i][0])
                    f = h5py.File(fname, "r")
                # load header
                a = f["Header"].attrs["Time"]
                z0 = f["Header"].attrs["Redshift"]
                h = f["Parameters"].attrs["HubbleParam"]
                #Omega_b = f["Parameters"].attrs["OmegaBaryon"]
                Omega_0 = f["Parameters"].attrs["Omega0"]
                OmegaLambda = f["Parameters"].attrs["OmegaLambda"]
                comoving = 1
                a = comm.bcast(a, root=0)
                z0 = comm.bcast(z0, root=0)
                h = comm.bcast(h, root=0)
                Omega_0 = comm.bcast(Omega_0, root=0)
                OmegaLambda = comm.bcast(OmegaLambda, root=0)

                if comoving == 1:
                    print("This is cosmological run. Scaling code values to physical value.")
                    print("a = {}, h = {}".format(a, h))
                    sys.stdout.flush()
                else:
                    print("This is non-cosmological run. Setting a = h = 1.")
                    sys.stdout.flush()
                    a = h = 1
                MassTable = f["Header"].attrs["MassTable"]
                print("Mass table: {}".format(MassTable))
                NumPart_Total = f["Header"].attrs["NumPart_Total"]
                Boxsize = f["Header"].attrs["BoxSize"]
                print("Total number of particles: {}".format(NumPart_Total))
                sys.stdout.flush()
                nfile = f["Header"].attrs["NumFilesPerSnapshot"]
                SPHlengthtocm = f['Parameters'].attrs["UnitLength_in_cm"]
                #SPHdensitytocgs = f['Units'].attrs["UnitDensity_in_cgs"]
                SPHmasstocgs = f['Parameters'].attrs["UnitMass_in_g"]
                SPHdensitytocgs = SPHmasstocgs/SPHlengthtocm**3
                Boxsize = comm.bcast(Boxsize, root=0)
                nfile = comm.bcast(nfile, root=0)
                SPHdensitytocgs = comm.bcast(SPHdensitytocgs, root=0)
                SPHmasstocgs = comm.bcast(SPHmasstocgs, root=0)
                f.close()
                sys.stdout.flush()
                # load particle data
                for j in range(nfile):
                    if nfile == 1:
                        fname = "{}.hdf5".format(snapfile[i][0])
                    else:
                        fname = "{}.{}.hdf5".format(snapfile[i][0], j)
                    f = h5py.File(fname, "r")
                    #d[i] = f
                    NumPart_ThisFile = f["Header"].attrs["NumPart_ThisFile"]
                    print("\nreading {}th file.".format(j))
                    print("Number of particles in this file: {}".format(NumPart_ThisFile))
                    sys.stdout.flush()
                    for key in alias_snap.keys():
                        try:
                            print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,f[alias_snap[key]].attrs["a_scaling"], f[alias_snap[key]].attrs["h_scaling"]))
                            sys.stdout.flush()
                        except: 
                            print("loading {}.\n\tmultipling by a^{} h^{} to get physical value".format(key,a_scaling[key], h_scaling[key]))
                            sys.stdout.flush()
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
                        sys.stdout.flush()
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
            except Exception as e:
                print(f"Error in rank {rank}: {e}")
                sys.stdout.flush()
                comm.Abort()
        comm.Barrier()

        # Step 1: Ensure all processes have Boxsize defined (not strictly necessary)

        if not is_snap_rank:

            a = 0
            z0 = 0
            h = 0
            Omega_0 = 0
            OmegaLambda = 0
            Boxsize = 0
            nfile = 0
            SPHdensitytocgs = 0
            SPHmasstocgs = 0
            a = comm.bcast(a, root=0)
            z0 = comm.bcast(z0, root=0)
            h = comm.bcast(h, root=0)
            Omega_0 = comm.bcast(Omega_0, root=0)
            OmegaLambda = comm.bcast(OmegaLambda, root=0)
            Boxsize = comm.bcast(Boxsize, root=0)
            nfile = comm.bcast(nfile, root=0)
            SPHdensitytocgs = comm.bcast(SPHdensitytocgs, root=0)
            SPHmasstocgs = comm.bcast(SPHmasstocgs, root=0)

            print(f"Omega_0:{Omega_0}")
            sys.stdout.flush()


        print("data_file_over")
        sys.stdout.flush()
        # Determine which data[j] this rank is responsible for (only relevant for storage ranks)
        # Initialize data size array
        all_sizes = {key: np.zeros(len(data), dtype=int) for key in data[0].keys()}
        print(f"Rank {rank}: Initialized data sizes.")
        sys.stdout.flush()
        # If the current process is not a stored process, perform the calculation task
        empty_buffer = np.array([], dtype=np.float32)
        key_tags = {key: hash(key) % 1000 for key in data[0].keys()}
        print(f"Rank {rank}. Key Tag:{key_tags}")
        sys.stdout.flush()
        for key in data[0].keys():
            tag = string_to_number(key) % 1000   # Same hash function as in the worker process
            if is_snap_rank:
                local_sizes = {}
                storage_rank = rank + work_size
            #for key in data[0].keys():
                print("Here is work_rank")
                print(f"Rank {rank}: Gathering data for key {key}.")
                sys.stdout.flush()
                for i in range(start_idx, end_idx):
                    local_sizes[key]= len(data[i][key])
                    print(f"Rank {rank}:storage_rank {storage_rank}.")
                    sys.stdout.flush()
                    comm.send((i, local_sizes[key]), dest=storage_rank, tag=rank+tag)
                    send_data = np.array(data[i][key], dtype=np.float32)
                    is_3d_coord = send_data.ndim == 2 and send_data.shape[1] == 3
                    if is_3d_coord:
                        send_data = send_data.ravel()
                        print(f"Rank {rank} (sender): Sending data of size {send_data.size} to Rank {storage_rank}")
                        #print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                        sys.stdout.flush()
                        CHUNK_SIZE = send_data.size // 3  
                        for j in range(3):
                            start_chunk_idx = j * CHUNK_SIZE
                            end_chunk_idx = start_chunk_idx + CHUNK_SIZE
                            chunk_data = send_data[start_chunk_idx:end_chunk_idx]
                            request_msg = "Please prepare to receive chunk " + str(j) + " for key: " + key
                            comm.send(request_msg, dest=rank+work_size, tag=rank+tag+1+j*1000)
                            # 等待接收方的确认
                            confirm_msg = comm.recv(source=rank+work_size, tag=rank+tag+2+j*1000)
                            print(f"Rank {rank}: {confirm_msg }")
                            sys.stdout.flush()
                            if confirm_msg == "Ready to receive chunk " + str(j) + " for key: " + key:
                                comm.Send(chunk_data, dest=rank+work_size, tag=rank+tag+3+j*1000)                
                    else:
                        #mpi_dtype = get_mpi_datatype(send_data.dtype)
                        #comm.Gatherv(sendbuf=send_data, recvbuf=None, root=storage_rank_for_j)
                        print(f"Rank {rank} (sender): Sending data of size {send_data.size} to Rank {storage_rank}")
                        #print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                        sys.stdout.flush()
                        request_from_storage = comm.recv(source=rank+work_size, tag=rank+tag+1)  #  接收来自 storage rank 的请求 这里 rank+4 是对应的存储进程
                        if request_from_storage == "Please send your data for key: " + key:
                            comm.Send(send_data, dest=rank+work_size, tag=rank+tag+2)
                        # Print the size of send_data
                print(f"Rank {rank}: Finished gathering for key {key}.")
                sys.stdout.flush()
                total, used, free = get_free_memory()
                print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                sys.stdout.flush()
                print(f"Rank {rank} (sender): Using tag {rank+tag} for sending data size.")
                sys.stdout.flush()
                print(f"Rank {rank} (sender): Using tag {rank+tag+1} for receiving request from storage rank.")
                sys.stdout.flush()
                print(f"Rank {rank} (sender): Using tag {rank+tag+2} for sending actual data.")
                sys.stdout.flush()
                #comm.Barrier()

                del  send_data
                sys.stdout.flush()
            elif is_storage_rank:  # If the current process is a stored process
                print("Here is storage_rank")
                sys.stdout.flush()
                work_rank = rank - work_size
                total, used, free = get_free_memory()
            #for key in data[0].keys():

                print(f"Rank {rank}: Waiting for data size for key {key}.")
                sys.stdout.flush()
                three_dim_keys = ['sphpos']
                is_3d_coord = key in three_dim_keys
                factor = 3 if is_3d_coord else 1
                # Receiving the size of the data for pre-allocation
                #print(f"Rank {rank}: tag {tag}.")
                #sys.stdout.flush()
                #print(f"Rank {rank}:work_rank {work_rank}.")
                #sys.stdout.flush()
                received_idx, data_size = comm.recv(source=work_rank, tag=work_rank+tag)
                #print(f"Rank {rank}: data_size for {key} : {data_size}.")
                #sys.stdout.flush()
                # Pre-allocating memory for the received data
                recv_data = np.empty(factor*data_size, dtype=np.float32)
                print(f"Rank {rank}: Receiving data for key {key}.")
                sys.stdout.flush()
                if is_3d_coord:
                    for j in range(3):
                        start_chunk_idx = j * data_size
                        end_chunk_idx = start_chunk_idx + data_size
                        # 等待发送方的请求
                        request_msg = comm.recv(source=work_rank, tag=work_rank+tag+1+j*1000)
                        print(f"Rank {rank}: {request_msg}")
                        sys.stdout.flush()
                        if request_msg == "Please prepare to receive chunk " + str(j) + " for key: " + key:
                            # 回复确认消息
                            confirm_msg = "Ready to receive chunk " + str(j) + " for key: " + key
                            comm.send(confirm_msg, dest=work_rank, tag=work_rank+tag+2+j*1000)
                            # 接收实际的数据块
                            chunk_data = np.empty(data_size, dtype=np.float32)
                            comm.Recv(chunk_data, source=work_rank, tag=work_rank+tag+3+j*1000)
                            recv_data[start_chunk_idx:end_chunk_idx] = chunk_data
                    original_data = recv_data.copy()
                    recv_data = original_data.reshape(-1, 3)
                else:
                    # Requesting the worker rank to send the data
                    comm.send("Please send your data for key: " + key, dest=work_rank, tag=work_rank+tag+1)
                    # Receiving the actual data
                    comm.Recv(recv_data, source=work_rank, tag=work_rank+tag+2)
                data[received_idx][key] = recv_data
                # 如果key是sphpos，则将recv_data还原为三维坐标
                #print(f"Rank: {rank}, Key: {key}, Merged data length: {len(data[received_idx][key])}")
                #sys.stdout.flush()
                #print(f"Rank {rank}, Key: {key}, Merged data length: {len(merged_data)}")
                #sys.stdout.flush()
                #print(f"Rank {rank} (sender): Using tag {rank+tag} for sending data size.")
                #sys.stdout.flush()
                #print(f"Rank {rank} (sender): Using tag {rank+tag+1} for receiving request from storage rank.")
                #sys.stdout.flush()
                #print(f"Rank {rank} (sender): Using tag {rank+tag+2} for sending actual data.")
                #sys.stdout.flush()
                total, used, free = get_free_memory()
                print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                sys.stdout.flush()
                #del recv_buffers[key]
            #comm.Barrier()


        #print("data:", data[0][key][0:2], data[1][key][0:2],data[2][key][0:2],data[3][key][0:2])
        #sys.stdout.flush()
        print("Memory usage with sys.getsizeof:", sys.getsizeof(data))
        sys.stdout.flush()
        print("Finish the data-reading part")
        print("Boxsize = " , Boxsize )
        print(f"Rank {rank}: Finished storage processing.")
        sys.stdout.flush()
        print("len_data:", len(data))
        sys.stdout.flush()
        #print("len_data:", len(data[0]['sphpos']), len(data[1]['sphpos']), len(data[2]['sphpos']), len(data[3]['sphpos']))
        #sys.stdout.flush()
        #if is_storage_rank:
        #    print(f"rank {rank}; sphpos_max: {np.max(data[0]['sphpos']*h)}")
        #    sys.stdout.flush()
        comm.Barrier()

        if is_snap_rank:
            del data
            


        # computing radial profiles
        # log radius
        #if is_storage_rank:
            #for i in range(len(snapfile)):
            #    r2 \
            #        = (data[i]["sphpos"].T[0] - data[i]["halopos"][0][0])**2 \
            #       + (data[i]["sphpos"].T[1] - data[i]["halopos"][0][1])**2\
            #       + (data[i]["sphpos"].T[2] - data[i]["halopos"][0][2])**2
                #data[i]["sphX"] = data[i]["sphpos"].T[0] 
                #data[i]["sphY"] = data[i]["sphpos"].T[1] 
                #data[i]["sphZ"] = data[i]["sphpos"].T[2] 


        def recv_from_storage_ii(ii, is_work_rank, is_storage_rank):
            data_temp = None  # 初始化 data_temp
            if is_work_rank:
                # 从对应的存储进程接收数据
                storage_rank_for_ii = ii + work_size
                data_temp_sp = comm.recv(source=storage_rank_for_ii, tag=ii)
            elif is_storage_rank and rank == (ii + work_size):
                # 发送数据到所有的工作进程
                for rank_work in range(work_size):
                    comm.send(data[ii]["sphpos"], dest=rank_work, tag=ii)
                    comm.send(data[ii]["sphpos"], dest=rank_work, tag=ii)
                    sys.stdout.flush()
            return data_temp


        ########################小内存###############
        def recv_from_storage_ii(ii, is_work_rank, is_storage_rank):
            data_temp = {}
            #comm.Barrier()
            if is_work_rank:
                print(f"rank {rank}: message_tag_work_rank: {ii * 1000 + rank}")
                sys.stdout.flush()
                storage_rank_for_ii = ii + work_size
                # 使用不同的tag接收键列表;l 
                keys = comm.recv(source=storage_rank_for_ii, tag=ii * 1000 + rank)
                # 为每个数据键接收数据
                for idx, key in enumerate(keys):
                    print(f"rank {rank}: message_key_tag_work_rank: {ii * 1000 + idx*1000 + 1 + rank}")
                    sys.stdout.flush()
                    total, used, free = get_free_memory()
                    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                    sys.stdout.flush()
                    data_temp[key] = comm.recv(source=storage_rank_for_ii, tag=ii * 1000 + idx*1000 + 1 + rank)
            elif is_storage_rank and rank == (ii + work_size):
                print(f"rank {rank}: message_tag_storage_rank: {ii * 1000}")
                sys.stdout.flush()
                keys = list(data[ii].keys())
                for rank_work in range(work_size):
                    # 使用不同的tag发送键列表
                    comm.send(keys, dest=rank_work, tag=ii * 1000 + rank_work)
                    # 为每个数据键发送数据
                    for idx, key in enumerate(keys):
                        print(f"rank {rank}: message_key_tag_storage_rank: {ii * 1000 + idx*1000 + 1 + rank_work}")
                        sys.stdout.flush()
                        comm.send(data[ii][key], dest=rank_work, tag=ii * 1000 + idx*1000 + 1 +rank_work)
            print(f"rank {rank} finish the data sending")
            #comm.Barrier()
            return data_temp
        # 使用该函数时，指定要传输的数据键


        ##################字节流##################
        def recv_from_storage_ii(ii, is_work_rank, is_storage_rank, chunk_size=10000):
            data_temp = {}
            tag_base = 1000  # 基础tag
            if is_work_rank:
                storage_rank_for_ii = ii + work_size
                # 首先接收数据键列表
                keys = comm.recv(source=storage_rank_for_ii, tag=tag_base * ii + rank)
                for idx, key in enumerate(keys):
                    # 接收数据块数量
                    num_chunks = comm.recv(source=storage_rank_for_ii, tag=tag_base * ii + idx*tag_base + 1 + rank)
                    # 接收每个数据块
                    data_bytes = bytearray()
                    for chunk_idx in range(num_chunks):
                        chunk = comm.recv(source=storage_rank_for_ii, tag=tag_base * ii + idx*tag_base + chunk_idx + 2 + rank)
                        data_bytes.extend(chunk)
                    # 将字节流转换回原始数据格式
                    data_temp[key] = pickle.loads(data_bytes)
            elif is_storage_rank and rank == (ii + work_size):
                keys = list(data[ii].keys())
                for rank_work in range(work_size):
                    # 发送数据键列表
                    comm.send(keys, dest=rank_work, tag=tag_base * ii + rank_work)
                    for idx, key in enumerate(keys):
                        # 将数据序列化为字节流
                        data_bytes = pickle.dumps(data[ii][key])
                        # 将字节流分块
                        chunks = [data_bytes[i:i + chunk_size] for i in range(0, len(data_bytes), chunk_size)]
                        num_chunks = len(chunks)
                        # 发送数据块数量
                        comm.send(num_chunks, dest=rank_work, tag=tag_base * ii + idx*tag_base + 1 + rank_work)
                        # 发送每个数据块
                        for chunk_idx, chunk in enumerate(chunks):
                            comm.send(chunk, dest=rank_work, tag=tag_base * ii + idx*tag_base + chunk_idx + 2 + rank_work)

            return data_temp



        #############################列表储存方法########################
        def chunk_data(data, chunk_size):
            """将数据分割为指定大小的块"""
            for i in range(0, len(data), chunk_size):
                yield data[i:i + chunk_size]

        def recv_from_storage_ii(ii, is_work_rank, is_storage_rank, chunk_size=5000000):
            comm.Barrier()
            data_temp = {}
            tag_base = 1000  # 基础tag
            if is_work_rank:
                print(f"rank {rank}: message_tag_work_rank: {ii * tag_base + rank}")
                storage_rank_for_ii = ii + work_size
                # 首先接收数据键列表
                keys = comm.recv(source=storage_rank_for_ii, tag=tag_base * ii + rank)
                for idx, key in enumerate(keys):
                    print(f"rank {rank}: message_key_tag_work_rank: {ii * tag_base + idx*tag_base + 1 + rank}")
                    sys.stdout.flush()
                    # 接收数据块数量
                    num_chunks = comm.recv(source=storage_rank_for_ii, tag=ii * tag_base + idx*tag_base + 1 + rank)
                    # 接收每个数据块
                    data_temp[key] = []
                    #data_bytes = bytearray()
                    for chunk_idx in range(num_chunks):
                        chunk = comm.recv(source=storage_rank_for_ii, tag=ii * tag_base + idx*tag_base + chunk_idx + 2 + rank)
                        #data_bytes.extend(chunk)
                        data_temp[key].extend(chunk)
                        # 假设data_temp[key]是一个列表或其他Python容器
                        size_in_bytes = sys.getsizeof(data_temp[key])/1e6
                        if chunk_idx%20 == 0:
                            print(f"rank {rank}: Size of data_temp[{key}]: {size_in_bytes} MB")
                            #print(f"Rank:  {rank}, Data: {data_temp[key]}")
                            sys.stdout.flush()
                        #handle_or_store_chunk(chunk)
                        del chunk
                    gc.collect()
                    print(f"rank {rank}: data_temp[key]_len: {len(data_temp[key])}")
                    sys.stdout.flush()
                    total, used, free = get_free_memory()
                    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                    sys.stdout.flush()
                    
            elif is_storage_rank and rank == (ii + work_size):
                print(f"rank {rank}: message_tag_storage_rank: {ii * tag_base}")
                sys.stdout.flush()
                keys = list(data[ii].keys())
                print(f"rank {rank}: keys: {keys}")
                sys.stdout.flush()
                for idx, key in enumerate(keys):
                    for rank_work in range(work_size):
                    # 发送数据键列表
                        comm.send(keys, dest=rank_work, tag=tag_base * ii + rank_work)
                        print(f"rank {rank}: message_key_tag_work_rank: {ii * tag_base + idx*tag_base + 1 + rank_work}")
                        sys.stdout.flush()
                        #print(f"rank {rank}: key: {key}")
                        #sys.stdout.flush()
                        data_key = data[ii][key]
                        print(f"rank {rank}: key: {key}, data_max = {np.max(data[ii][key])}")
                        data_in_bytes = sys.getsizeof(data[ii][key])/1e6
                        print(f"rank {rank}: Size of data_temp[{key}]: {data_in_bytes} MB")
                        sys.stdout.flush()
                        #data_bytes = pickle.dumps(data[ii][key])
                        chunks = list(chunk_data(data_key, chunk_size))
                        num_chunks = len(chunks)
                        print(f"rank {rank}: num_chunks: {num_chunks}")
                        comm.send(num_chunks, dest=rank_work, tag=ii * tag_base + idx*tag_base + 1 + rank_work)
                        for chunk_idx, chunk in enumerate(chunks):
                            comm.send(chunk, dest=rank_work, tag=ii * tag_base + idx*tag_base + chunk_idx + 2 + rank_work)
                        total, used, free = get_free_memory()
                        print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                        sys.stdout.flush()
                        del chunks
                        del data_key
            comm.Barrier()
            return data_temp





        ################################numpy数组储存方法#############
        def recv_from_storage_ii(ii, is_work_rank, is_storage_rank, chunk_size=6000000):
            tag_base = 1000  # 设定一个基础的tag值
            data_temp = {}

            if is_work_rank:
                storage_rank_for_ii = ii + work_size  # 定义储存进程的rank
                keys = comm.recv(source=storage_rank_for_ii, tag=tag_base * ii + rank)
                print(f"rank {rank}: received keys: {keys}")
                for idx, key in enumerate(keys):
                    shape = comm.recv(source=storage_rank_for_ii, tag=(tag_base * ii + idx * tag_base + rank+1))
                    total_size = np.prod(shape)
                    print(f"rank {rank}: message_key_tag_storage_rank: {ii * tag_base + idx*tag_base + rank + 1}")
                    sys.stdout.flush()
                    print(f"rank {rank}: key {key}, total_size: {total_size}")
                    num_chunks = (total_size + chunk_size - 1) // chunk_size
                    data_temp[key] = np.empty(shape, dtype=np.float64)
                    #actual_chunk_size = min(chunk_size, total_size - chunk_idx * chunk_size)
                    #chunk = np.empty(actual_chunk_size, dtype=np.float64)
                    rank_base = num_chunks
                    for chunk_idx in range(num_chunks):
                        #if chunk_idx != num_chunks-1:
                            #chunk = np.empty(chunk_size, dtype=np.float64)
                        #elif chunk_idx == num_chunks-1:
                            #chunk_end_size = total_size%chunk_size
                            #chunk = np.empty(chunk_end_size, dtype=np.float64)
                        actual_chunk_size = min(chunk_size, total_size - chunk_idx * chunk_size)
                        chunk = np.empty(actual_chunk_size, dtype=np.float64)
                        comm.Recv(chunk, source=storage_rank_for_ii, tag=(ii*tag_base + idx * tag_base + chunk_idx + rank*rank_base + 2))
                        start_index = chunk_idx * chunk_size
                        end_index = start_index  + actual_chunk_size
                        # Calculate the right index in the 3D array
                        # Assuming the data is flattened in C-style order
                        ind = np.unravel_index(range(start_index, end_index), shape)
                        data_temp[key][ind] = chunk
                        if key == "sphpos":
                            # 接收端
                            print(f"Receiving chunk {chunk_idx} of size {len(chunk)} for key {key} with tag {ii*tag_base + idx * tag_base + chunk_idx + rank*rank_base + 2}")
                            sys.stdout.flush()
                            # 打印调试信息
                            print(f"Chunk {chunk_idx}: start_index={start_index}, end_index={end_index}, actual_chunk_size={actual_chunk_size}")
                            sys.stdout.flush()
                            print(f"rank {rank}: key: {key} chunk: {chunk}")
                            sys.stdout.flush()
                            print(f"rank {rank}: len_chunk: {len(chunk)}")
                            sys.stdout.flush()
                            print(f"rank {rank}: chunk_type: {type(chunk)}")
                            sys.stdout.flush()
                            print(f"rank {rank}: chunk_dtype: {chunk.dtype}")
                            sys.stdout.flush()
                            print(f"rank {rank}: actual_chunk_size: {actual_chunk_size}")
                            sys.stdout.flush()
                            sphpos_max = np.max(data_temp[key]*h)
                            print(f"rank {rank}: key: {key} data_temp = {sphpos_max}")
                            sys.stdout.flush()
                            print(f"rank {rank}: key: {key} ind = {ind}")
                            sys.stdout.flush()
                            # 确保sphpos_max不超过500 Mpc
                            if sphpos_max >= 500:
                                print(f"rank {rank}: chunk_idx: {chunk_idx}")
                                sys.stdout.flush()
                            assert sphpos_max <= 500, "sphpos_max 的值异常，超过了预期的最大值"
                        #data_temp[key][start_index:end_index] = chunk
                        size_in_bytes = sys.getsizeof(data_temp[key])/1e6
                        if chunk_idx%20 == 0:
                            print(f"rank {rank}: key {key}, chunk {chunk_idx} received")
                            sys.stdout.flush()
                            print(f"rank {rank}: Size of data_temp[{key}]: {size_in_bytes} MB")
                            sys.stdout.flush()
                            print(f"Chunk {chunk_idx}: start_index={start_index}, end_index={end_index}, actual_chunk_size={actual_chunk_size}")
                            sys.stdout.flush()
                    del chunk
                    gc.collect()
                    total, used, free = get_free_memory()
                    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                    sys.stdout.flush()
            elif is_storage_rank and rank == (ii + work_size):
                keys = list(data[ii].keys())  # 获取数据的所有键
                for idx, key in enumerate(keys):
                    for rank_work in range(work_size):
                        comm.send(keys, dest=rank_work, tag=(tag_base * ii + rank_work))
                        print(f"rank {rank}: sent keys to rank {rank_work}")
                        sys.stdout.flush()
                        shape = data[ii][key].shape
                        print(f"rank {rank}: key: {key}, data_max = {np.max(data[ii][key]*h)}")
                        sys.stdout.flush()
                        comm.send(shape, dest=rank_work, tag=(tag_base * ii + idx * tag_base + rank_work + 1))
                        print(f"rank {rank}: message_key_tag_storage_rank: {ii * tag_base + idx*tag_base + rank_work + 1}")
                        sys.stdout.flush()
                        total_size = np.prod(shape)
                        print(f"rank {rank}: key {key}, total_size: {total_size} sent to rank {rank_work}")
                        sys.stdout.flush()
                        chunks = [data[ii][key].reshape(-1)[i:i + chunk_size].astype(np.float64) for i in range(0, total_size, chunk_size)]
                        num_chunks = (total_size + chunk_size - 1) // chunk_size
                        rank_base = num_chunks
                        for chunk_idx, chunk in enumerate(chunks):
                            # 发送端
                            print(f"Sending chunk {chunk_idx} of size {len(chunk)} from key {key} with tag {tag_base * ii + idx * tag_base + chunk_idx + rank_work*rank_base + 2 }")
                            sys.stdout.flush()
                            actual_chunk_size = min(chunk_size, total_size - chunk_idx * chunk_size)
                            if key == "sphpos":
                                print(f"rank {rank}: key: {key} chunk: {chunk}")
                                sys.stdout.flush()
                                print(f"rank {rank}: len_chunk: {len(chunk)}")
                                sys.stdout.flush()
                                print(f"rank {rank}: chunk_type: {type(chunk)}")
                                sys.stdout.flush()
                                print(f"rank {rank}: chunk_dtype: {chunk.dtype}")
                                sys.stdout.flush()
                                print(f"rank {rank}:  chunk_max = {np.max(chunk)}")
                            comm.Send(chunk, dest=rank_work, tag=(tag_base * ii + idx * tag_base + chunk_idx + rank_work*rank_base + 2 ))
                            size_in_bytes = sys.getsizeof(data[ii][key])/1e6
                            if chunk_idx%20 == 0:
                                print(f"rank {rank}: Size of data_temp[{key}]: {size_in_bytes} MB")
                                #print(f"Rank:  {rank}, Data: {data_temp[key]}")
                                sys.stdout.flush()
                                print(f"rank {rank}: key {key}, chunk {chunk_idx} sent to rank {rank_work}")
                                sys.stdout.flush()
                        total, used, free = get_free_memory()
                        print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                        sys.stdout.flush()
            comm.Barrier()  # 确保所有进程都到达这个点
            return data_temp


        os.environ['PYTHONIOENCODING'] = 'UTF-8'
        Snap_num = len(snapfile)
        MpcTocm = 3.08567758*10**24

        print("Start the DM_IGM calucalte part")
        sys.stdout.flush()
        #The shifted coordinates when light cone passes through 1 BOX
        X_Bound_shift = 0
        Y_Bound_shift = 0
        Z_Bound_shift = 0
        X_num = 2
        Y_num = 2
        LC_num = 4
        n_bins = 25
        z_temp_tot = []
        z_list_tot =  []
        a_list_tot = []
        dz_tot = []
        DM_IGM_num = n_bins

        ne_LC_shifted_tot = []
        ne_LC_Ion_shifted_tot = []
        HI_LC_shifted_tot = []
        DM_IGM_LC_tot = []
        DHI_IGM_LC_tot = []
        Bin_centers_shifted_tot = []
        Distacne = []
        start_time = time.time() 
        z_temp = 0 
        LC_length_total = 0
        index_z = 0
        overlap_range = 10
        #z_max = 0.216
        Bin_num = 200
        mp = m_p.to(u.g).value

        all_results = None
        all_results_ne = []
        all_results_nHI = []
        for ii in range(Snap_num):
            comm.Barrier
            if is_work_rank:
                ne_LC_shifted = np.zeros([LC_num, n_bins])
                ne_LC_Ion_shifted = np.zeros([LC_num, n_bins])
                DM_IGM_LC = np.zeros([LC_num, DM_IGM_num]) 
                DHI_IGM_LC = np.zeros([LC_num, DM_IGM_num]) 
                Lbox =  Boxsize
                #L = Lbox-1.0/10*Boxsize
                L = Lbox
                print("Rank {}: Start the DM calucalte part of{}".format(rank, snapfile[ii][0]))
                sys.stdout.flush()
                sphX_bins = np.linspace(0, Boxsize, Bin_num)
                sphY_bins = np.linspace(0, Boxsize, Bin_num)
                sphZ_bins = np.linspace(0, Boxsize, Bin_num)
                z_low = redshifts[ii]
                #z_up = redshifts[ii+1]
                z_up = 1.37
                #tag =  string_to_number('z_temp') % 1000
                #request_from_storage = comm.recv(source=rank+work_size, tag=rank+tag+ii+1)
                #print(f"rank {rank} received the request from rank{rank+work_size}")
                #sys.stdout.flush()
                #print(f"the message is {request_from_storage}")
                #sys.stdout.flush()
                #print(request_from_storage ==  "Please prepare to receive redshifts for Box" + str(ii))
                #sys.stdout.flush()
                #if request_from_storage == ("Please prepare to receive redshifts for Box" + str(ii)):
                    #confirm_msg = "Please send redshits for Box" + str(ii)
                    #print(f"rank {rank} {confirm_msg}")
                    #z_up = comm.bcast(z_up, root=0)
                    #z_temp = comm.bcast(z_temp, root=0)
                    #comm.send(confirm_msg,  dest=rank+work_size, tag=rank+tag+ii+2)
                z_temp = comm.bcast(z_temp if rank == 0 else None, root=0)
                z_up = comm.bcast(z_up if rank == 0 else None, root=0)
                print(f"rank {rank} z_up: {z_up}")
                print(f"rank {rank} z_temp: {z_temp}")
                sys.stdout.flush()
                data0 = recv_from_storage_ii(ii, is_work_rank, is_storage_rank)
                total, used, free = get_free_memory()
                print(f"Rank: {rank}, before del D0: Total: {total}MB, Used: {used}MB, Free: {free}MB")
                sys.stdout.flush()
                sphpos_0 = data0["sphpos"][0]*h
                print(f"rank {rank}: data0[sphpos][0] = {sphpos_0}")
                sphpos = data0["sphpos"]*h
                print(f"rank {rank}: len_pos = {len(sphpos)}")
                print(f"rank {rank}: sphpos_max = {np.max(sphpos)}")
                print(f"rank {rank}: sphpos_min = {np.min(sphpos)}")
                # 进行 query_ball_point 调用
                Smoothlen = data0['smoothlen']
                bin_size = Boxsize / Bin_num
                dx = sphX_bins[1] - sphX_bins[0]
                dy = sphY_bins[1] - sphY_bins[0]
                dz = sphZ_bins[1] - sphZ_bins[0]
                diag = np.sqrt(2)/2*dx
                for i in range(len(Smoothlen)):
                    Smoothlen[i] = max(Smoothlen[i], diag)   
                print("Smoothlen = " , len(Smoothlen))
                sys.stdout.flush
                sphX =  data0["sphpos"].T[0]*h
                sphY =  data0["sphpos"].T[1]*h
                sphZ =  data0["sphpos"].T[2]*h 
                #sphX = data0["sphX"]*h
                #sphY = data0["sphX"]*h
                #sphZ = data0["sphZ"]*h
                F_e = data0["n_e"]
                print(len(data0))
                total, used, free = get_free_memory()
                print(f"Rank: {rank}, After del D0: Total: {total}MB, Used: {used}MB, Free: {free}MB")
                sys.stdout.flush()
                sys.stdout.flush
                #F_HI = data[ii]["n_HI"]
                #F_HII = data[ii]["n_HII"]
                #F_HeI = data[ii]["n_HeI"]
                #F_HeII = data[ii]["n_HeII"]
                #F_HeIII = data[ii]["n_HeIII"]
                dS = bin_size**2
                dV = (bin_size*MpcTocm)**3
                SPHmass_o = data0["sphmass"] #################The SPHmass not considering the Smoothing length###########
                SPHmass_cgs = SPHmass_o*SPHmasstocgs
                SPHrho = data0["rho"]*SPHdensitytocgs###density
                f_e = data0['n_e']
                f_HI = data0['n_HI']
                del  data0
                #f_nHII = data[ii]['n_HII']
                #f_nHeI = data[ii]['n_HeI']
                #f_nHeII = data[ii]['n_HeII']
                #f_nHeIII = data[ii]['n_HeIII']
                random_num_0_2 = 0
                m = 0
                n = 0
                o = 0
                # 达到高红移处，对两个BOX进行重叠处理
                while (z_temp < z_up):
                    print(f"rank {rank}: z_temp<z_up")
                    sys.stdout.flush()
                    print(f"rank {rank}: z_temp = {z_temp}")
                    sys.stdout.flush()
                    print(f"rank {rank}: z_up = {z_up}")
                    sys.stdout.flush()
                    if rank == 0:       
                        d_index = np.zeros(3)
                        d_index[0] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
                        d_index[1] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
                        d_index[2] = random.uniform(0, 1) if random.random() < 0.5 else random.uniform(-1, 0)
                        random_num_0_2 = random.randint(0, 2)
                        d_index[random_num_0_2] = 1*np.sign(d_index[random_num_0_2])
                        major_axis = d_index[random_num_0_2]
                        m = 1/d_index[0]
                        n = 1/d_index[1]
                        o = 1/d_index[2]
                        #random_num_0_2 = comm.bcast(random_num_0_2, root=0)
                        #m = comm.bcast(m, root=0)
                        #n = comm.bcast(n, root=0)
                        #o = comm.bcast(o, root=0)
                    random_num_0_2 = comm.bcast(random_num_0_2 if rank == 0 else None, root=0)
                    m = comm.bcast(m if rank == 0 else None, root=0)
                    n = comm.bcast(n if rank == 0 else None, root=0)
                    o = comm.bcast(o if rank == 0 else None, root=0)
                    major_axis = comm.bcast(major_axis if rank == 0 else None, root=0)
                    print(f"m ,n, o: {m, n ,o}")
                    sys.stdout.flush()
                    LOS = np.array([L/m, L/n, L/o])
                    nmo = n * m * o
                    mo = m*o
                    no = n*o
                    nm = m*n
                    #image = np.array([n*L, m*L, nm*L])
                    print("m,n,o, LOS = ", m, n, o, LOS)
                    sys.stdout.flush()  
                    # Calculate unit vectors in new coordinate system
                    u3 = (np.array([no, mo, nm]) / (no**2 + mo**2 + nm**2)**0.5)
                    axis = np.argmin([no, mo, nm])
                    u1 = np.zeros(3)
                    u1[axis] = 1
                    u1 = np.cross(u1, u3)
                    u1 /= np.linalg.norm(u1)
                    u2 = np.cross(u3, u1)
                    u2 /= np.linalg.norm(u2)


                    if random_num_0_2 == 0:  #YZ Plane
                        delta_alpha = 1/n
                        delta_delta = 1/o
                        # Calculate field limits
                        alpha_max = np.arctan(delta_alpha/2)
                        delta_max = np.arctan(delta_alpha/2)
                    elif random_num_0_2 == 1: #XZ Plane
                        delta_alpha = 1/m
                        delta_delta = 1/o
                        # Calculate field limits
                        alpha_max = np.arctan(delta_alpha/2)
                        delta_max = np.arctan(delta_alpha/2)
                    elif random_num_0_2 == 2: #XY Plane
                        delta_alpha = 1/m
                        delta_delta = 1/n
                        # Calculate field limits
                        alpha_max = np.arctan(delta_alpha/2)
                        delta_max = np.arctan(delta_alpha/2)

                    LC_length = sqrt(sum(LOS**2))
                    #Calculate the new system 
                    #tan_alpha = np.sum(sphpos * u1, axis=1) / np.sum(sphpos * u3, axis=1)
                    #tan_delta = np.sum(sphpos * u2, axis=1) / np.sum(sphpos * u3, axis=1)
                    # Select light cone within field limits
                    #in_field = np.abs(tan_alpha) <= alpha_max
                    #in_field &= np.abs(tan_delta) <= delta_max


                    Bin_edges = np.linspace(0, LC_length, n_bins+1)
                    Bin_edges_shifted = np.linspace(LC_length_total, LC_length_total+LC_length, n_bins+1)
                    Bin_centers = (Bin_edges[:-1] + Bin_edges[1:]) / 2
                    Bin_centers_shifted = (Bin_edges_shifted[:-1] + Bin_edges_shifted[1:]) / 2
                    print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
                    sys.stdout.flush()
                    print("  Bin_centers  =",   Bin_centers_shifted)
                    sys.stdout.flush()
                    print("  LC_length  =",   LC_length )
                    sys.stdout.flush()
                    Bin_centers_shifted_tot.append(Bin_centers_shifted)
                    Bin_centers_pos = np.array([u3*x for x in Bin_centers])
                    h_smooth_max = np.max(Smoothlen)
                    X_shift = np.linspace(0, Lbox, X_num+1)
                    Y_shift = np.linspace(0, Lbox, Y_num+1)
                    LC_origin = np.zeros([(X_num)*(Y_num),3])
                    for i in range(X_num):
                        for j in range(Y_num):
                            LC_origin[i*Y_num+j, 0] = X_shift[i] + X_Bound_shift
                            LC_origin[i*Y_num+j, 1] = Y_shift[j] + Y_Bound_shift
                            LC_origin[i*Y_num+j, 2] = Z_Bound_shift
                    LC_shifted = np.array([Bin_centers_pos+x for x in LC_origin])
                    # Apply periodic boundary conditions to the x and y coordinates
                    LC_shifted[:, :, 0] %= Lbox
                    LC_shifted[:, :, 1] %= Lbox
                    LC_shifted[:, :, 2] %= Lbox
                    if ii == 0:
                        LC_1000_1 = LC_shifted
                    # Apply wrap-around for x and y coordinates that are less than 0
                    LC_shifted[:, :, 0] += Lbox * (LC_shifted[:, :, 0] < 0)
                    LC_shifted[:, :, 1] += Lbox * (LC_shifted[:, :, 1] < 0)
                    LC_shifted[:, :, 2] += Lbox * (LC_shifted[:, :, 2] < 0)
                    print(f"len_LC_shifted: {len(LC_shifted)}")
                    print("LC_shifted shape:", LC_shifted.shape)
                    sys.stdout.flush()
                    #################### 大尺度结构#################
                    z_list = np.array([output1 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #redshift
                    a_list = np.array([output2 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #scale factor
                    dz = np.zeros(len(z_list))
                    dz =  z_list[1:] - z_list[:-1]
                    z_list_tot.append(z_list)
                    a_list_tot.append(a_list)
                    dz_tot.append(z_list[1:] - z_list[:-1])
                    print("  LC_length  =",   LC_length )
                    sys.stdout.flush()
                    #comm = MPI.COMM_WORLD
                    #rank = comm.Get_rank()  # 获取当前进程的编号
                    #size = comm.Get_size()  # 获取总进程数
                    print(f"rank {rank}:size: {size}")
                    sys.stdout.flush()
                    # 根据光锥数量分配任务
                    tasks_per_process = LC_num // work_size

                    start_task = rank * tasks_per_process
                    if rank == work_size - 1:  # 最后一个进程
                        end_task = LC_num
                    else:
                        end_task = start_task + tasks_per_process
                    print(f"rank {rank}: start_task, end_task: {start_task}, {end_task}")
                    sys.stdout.flush()
                    all_results = []

                    # 为每个进程分配任务
                    for task in range(start_task, end_task):
                        k = task
                        results_ne_for_current_LC = []
                        results_HI_for_current_LC = []
                        for i in range(n_bins):
                            result_ne = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_e, mp, Smoothlen)
                            #print(f"result : {result }")
                            #sys.stdout.flush()
                            results_ne_for_current_LC.append(result_ne)
                            result_nHI = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos, h_smooth_max, Lbox, SPHmass_cgs, f_HI, mp, Smoothlen)
                            results_HI_for_current_LC.append(result_nHI)
                        all_results_ne.append(results_ne_for_current_LC)
                        all_results_nHI.append(results_HI_for_current_LC)
                    print(f"all_results_ne {all_results_ne}")
                    print(f"all_results_HI {all_results_nHI}")
                    sys.stdout.flush()
                    # 汇总所有结果
                    print(f"rank: {rank}: Root: gather start.")
                    sys.stdout.flush()
                    gathered_results_ne = comm.gather(all_results_ne, root=0)
                    gathered_results_nHI = comm.gather(all_results_nHI, root=0)
                    print(f"rank: {rank}: Root: gather completed.")
                    sys.stdout.flush()
                    if rank == 0:  # 主进程
                        print(f"gathered_results:{gathered_results_ne}")
                        sys.stdout.flush()
                        gathered_results_ne = [result for result in gathered_results_ne if result is not None]
                        gathered_results_nHI = [result for result in gathered_results_nHI if result is not None]
                        print(f"gathered_results:{gathered_results_ne}")
                        sys.stdout.flush()
                        ne_LC_shifted = np.zeros((LC_num, n_bins))
                        nHI_LC_shifted = np.zeros((LC_num, n_bins))
                        idx = 0  # 追踪当前处理的k
                        for proc_results1, proc_results2 in zip(gathered_results_ne, gathered_results_nHI):
                        # 对于每个进程的结果
                            for LC_results1, LC_results2 in zip(proc_results1, proc_results2):  # 对于每个LC的结果
                                for i in range(n_bins):
                                    ne_LC_shifted[idx][i] = LC_results1[i]
                                    nHI_LC_shifted[idx][i] = LC_results2[i]
                                idx += 1
                        # 针对ne_LC_shifted的后处理
                        for i in range(LC_num):
                            for j in range(DM_IGM_num-1):
                                if len(DM_IGM_LC_tot) == 0:
                                    DM_IGM_LC[i][0] = c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                    DHI_IGM_LC[i][0] = c/H_0*nHI_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                else:
                                    DM_IGM_LC[i][0] = DM_IGM_LC_tot[len(DM_IGM_LC_tot)-1][i][-1] +  c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                    DHI_IGM_LC[i][0] = DHI_IGM_LC_tot[len(DHI_IGM_LC_tot)-1][i][-1] +  c/H_0*nHI_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                DM_IGM_LC[i][j+1] = DM_IGM_LC[i][j] + c/H_0*ne_LC_shifted[i][j+1]*(1+z_list[j+1])*dz[j+1]/np.sqrt(Omega_0*(1+z_list[j+1])**3+Omega_Lambda)*1e6
                                DHI_IGM_LC[i][j+1] = DHI_IGM_LC[i][j] + c/H_0*nHI_LC_shifted[i][j+1]*(1+z_list[j+1])*dz[j+1]/np.sqrt(Omega_0*(1+z_list[j+1])**3+Omega_Lambda)*1e6
                        #print(f"DM_IGM_LC:{DM_IGM_LC}")
                        #sys.stdout.flush()
                        ne_LC_shifted_tot.append(copy.copy(ne_LC_shifted))
                        DM_IGM_LC_tot.append(copy.copy(DM_IGM_LC))
                        nHI_LC_shifted_tot.append(copy.copy(nHI_LC_shifted))
                        DHI_IGM_LC_tot.append(copy.copy(DHI_IGM_LC))

                    X_Bound_shift += L/(m*(random_num_0_2 != 0) + np.sign(m)*(random_num_0_2 == 0))
                    Y_Bound_shift += L/(n*(random_num_0_2 != 1) + np.sign(n)*(random_num_0_2 == 1))
                    Z_Bound_shift += L/(o*(random_num_0_2 != 2) + np.sign(o)*(random_num_0_2 == 2))
                    if rank == 0:
                        print("Before update: LC_length_total =", LC_length_total)
                        sys.stdout.flush()
                        print("LC_length =", LC_length)
                        sys.stdout.flush()
                    LC_length_total +=  LC_length
                    if rank == 0:
                        print("After update: LC_length_total =", LC_length_total)
                        print("LC_length =", LC_length)
                        sys.stdout.flush()
                        print("z_low: ", z_low, "z_up: ", z_up, "z_temp: ", z_temp)
                        sys.stdout.flush()
                    D_C_up = comoving_distance(z_up)
                    D_C = comoving_distance(z_temp)
                    if rank == 0:
                        print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total,  "LC_length: ", LC_length)
                        sys.stdout.flush()
                    z_temp,_ = find_redshift_and_scale_factor(LC_length_total)
                    z_temp = comm.bcast(z_temp if rank == 0 else None, root=0)
                    D_C = comoving_distance(z_temp)
                    z_temp_tot.append(z_temp)
                    if rank == 0:
                        print("Bound = ", X_Bound_shift,Y_Bound_shift,Z_Bound_shift )
                        sys.stdout.flush()
                        print("z_low: ", z_low, "z_up: ", z_up, "z_temp_update: ", z_temp)
                        sys.stdout.flush()
                        print("D_C_up: ", D_C_up, "DC_update: ", D_C , "LC_length_total_update: ", LC_length_total )
                        sys.stdout.flush()

                    index_z += 1
                sphpos_joint_tot = []
                SPHmass_cgs_joint_tot = []
                SPHrho_joint_tot = []
                f_e_joint_tot = []
                f_HI_joint_tot = []
                #f_nHeII_joint_tot = []
                #f_nHeIII_joint_tot = []
                Smoothlen_joint_tot = []
                if (z_temp >= z_up) & (z_temp<z_max):
                    print("z_temp>=z_up")
                    sys.stdout.flush()
                    print("z_temp",z_temp)
                    sys.stdout.flush()
                    print("z_up",z_up)
                    sys.stdout.flush()
                    data1 = recv_from_storage_ii(ii+1, is_work_rank, is_storage_rank)
                    total, used, free = get_free_memory()
                    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                    sys.stdout.flush()
                    print(f"data1_len: {len(data1)}")
                    sys.stdout.flush()
                    # 计算重叠区域的范围（立方体边长）
                    overlap_range = 10.0  # 重叠区域为一个立方体，边长为10Mpc
                    # 计算重叠区域的起始和结束坐标
                        # 计算重叠区域的起始和结束坐标
                    SPHmass_o_low = SPHmass_o
                    SPHrho_low = SPHrho
                    sphpos_up = data1['sphpos']*h
                    sphX_up =  data1["sphpos"].T[0]*h
                    sphY_up =  data1["sphpos"].T[1]*h 
                    sphZ_up =  data1["sphpos"].T[2]*h 
                    F_e_up =data1["n_e"]
                    #F_HI_up = data[ii+1]["n_HI"]
                    #F_HII_up = data[ii+1]["n_HII"]
                    #F_HeI_up = data[ii+1]["n_HeI"]
                    #F_HeII_up = data[ii+1]["n_HeII"]
                    #F_HeIII_up = data[ii+1]["n_HeIII"]
                    SPHmass_o_up = data1["sphmass"] #################The SPHmass not considering the Smoothing length###########
                    SPHmass_cgs_up = SPHmass_o_up*SPHmasstocgs
                    SPHrho_up = data1["rho"]*SPHdensitytocgs###density
                    f_e_up = data1['n_e']
                    f_HI_up = data1['n_HI']
                    #f_nHII_up = data[ii+1]['n_HII']
                    #f_nHeI_up = data[ii+1]['n_HeI']
                    #f_nHeII_up = data[ii+1]['n_HeII']
                    #f_nHeIII_up = data[ii+1]['n_HeIII']
                    Smoothlen_up = data1['smoothlen']
                    #print("Smoothlen",len(Smoothlen))
                    #print("Smoothlen_up",len(Smoothlen_up))
                    #sys.stdout.flush()
                    del data1
                    for i in range(len(Smoothlen_up)):
                        Smoothlen_up[i] = max(Smoothlen_up[i], diag)   
                    Lbox = Boxsize
                    kdtree_low = cKDTree(sphpos)
                    kdtree_up = cKDTree(sphpos_up)
                    indices_low_tot = []
                    indices_up_tot = []
                
                    LC_length = sqrt(sum(LOS**2))-overlap_range/2
                    L_ratio = LC_length/sqrt(sum(LOS**2))
                    #Calculate the new system
                    Bin_edges = np.linspace(0, LC_length, n_bins+1)
                    Bin_edges_shifted = np.linspace(LC_length_total, LC_length_total+LC_length, n_bins+1)
                    Bin_centers_shifted = (Bin_edges_shifted[:-1] + Bin_edges_shifted[1:]) / 2
                    Bin_centers = (Bin_edges[:-1] + Bin_edges[1:]) / 2
                    #print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
                    #print("  Bin_centers  =",   Bin_centers_shifted)
                    #print("  LC_length  =",   LC_length )
                    Bin_centers_shifted_tot.append(Bin_centers_shifted)
                    Bin_centers_pos = np.array([u3*x for x in Bin_centers])
                    print('Bin_edges_bound = ', Bin_edges_shifted[0], Bin_edges_shifted[-1])
                    print("  Bin_centers  =",   Bin_centers_shifted)
                    print("  LC_length  =",   LC_length )
                    sys.stdout.flush()
                    h_smooth_max = np.max(Smoothlen)
                    h_smooth_max_up = np.max(Smoothlen_up)
                    h_smooth_max = max(h_smooth_max, h_smooth_max_up)
                    X_shift = np.linspace(0, Lbox, X_num+1)
                    Y_shift = np.linspace(0, Lbox, Y_num+1)
                    LC_origin = np.zeros([(X_num)*(Y_num),3])
                    for i in range(X_num):
                        for j in range(Y_num):
                            LC_origin[i*Y_num+j, 0] = X_shift[i] + X_Bound_shift
                            LC_origin[i*Y_num+j, 1] = Y_shift[j] + Y_Bound_shift
                            LC_origin[i*Y_num+j, 2] = Z_Bound_shift
                            # 指定查询范围的边界坐标
                            #xmin, xmax = min(sphpos[:, 0]), max(sphpos[:, 0])
                            #ymin, ymax = min(sphpos[:, 1]), max(sphpos[:, 1])
                    if np.sign(o)  > 0:
                        imin, imax = LC_origin[i*Y_num+j, 2]%Lbox, (LC_origin[i*Y_num+j, 2] + overlap_range*np.sign(o))%Lbox
                    if np.sign(o)  < 0:
                        imax, imin = LC_origin[i*Y_num+j, 2]%Lbox, (LC_origin[i*Y_num+j, 2] + overlap_range*np.sign(o))%Lbox
                    # 找到所有满足条件的粒子的索引
                    print("imax, imin = ", imax, imin)
                    sys.stdout.flush()
                    if imax >= imin:
                        print( "LC_length_total1: ", LC_length_total,  "LC_length1",  LC_length)
                        sys.stdout.flush()
                        print("random_num_0_2:", random_num_0_2)
                        sys.stdout.flush()
                        print("imin:", imin)
                        sys.stdout.flush()
                        print("imax:", imax)
                        sys.stdout.flush()
                        print("sphpos.shape:", sphpos.shape)
                        sys.stdout.flush()
                        print("sphpos_up.shape:", sphpos_up.shape)
                        sys.stdout.flush()
                        print("selected index: ", (sphpos[:, 2] >= imin) & (sphpos[:, 2] <= imax))
                        sys.stdout.flush()
                        print("index length: ", len((sphpos[:, 2] >= imin) & (sphpos[:, 2] <= imax)))
                        sys.stdout.flush()
                        print("index_selected length: ", len(sphpos[(sphpos[:, 2] >= imin) & (sphpos[:, 2] <= imax)]))
                        sys.stdout.flush()
                        print(f"rank {rank}: kdtree_search",  kdtree_low.query_ball_point(sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)], r=0))
                        sys.stdout.flush()
                        selected_indices = (sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)
                        fixed_query_point = [1, 1, 1]  # 用固定的坐标代替 sphpos 中的条件
                        #indices_low = kdtree_low.query_ball_point(fixed_query_point, r=0)
                        indices_low = safe_query_ball_point(kdtree_low, sphpos[(sphpos[:, 2] >= imin) & (sphpos[:, 2] <= imax)])
                        indices_up = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, 2] >= imin) & (sphpos_up[:, 2] <= imax)])
                        indices_low = [item for sublist in indices_low for item in sublist]
                        indices_up = [item for sublist in indices_up for item in sublist]
                        rest_indices_up1 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, 2] <= imin)])
                        rest_indices_up2 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, 2] >= imax)])
                        rest_indices_up1 = [item for sublist in rest_indices_up1 for item in sublist]
                        rest_indices_up2 = [item for sublist in rest_indices_up2 for item in sublist]
                        weight_up = (imax - sphX_up[indices_up]) / overlap_range
                        weight_low= 1.0 - (imax - sphX[indices_low]) / overlap_range
                        sphpos_up_nonover1 = sphpos_up[rest_indices_up1]       
                        sphpos_low_overlap = sphpos[indices_low] ##choose the position of the two BOXes 
                        sphpos_up_overlap = sphpos_up[indices_up]
                        sphpos_up_nonover2 = sphpos_up[rest_indices_up2]
                        SPHmass_cgs_up_nonover1 = SPHmass_o_up[rest_indices_up1]*SPHmasstocgs  ##Non-overlapping particles in lower box 
                        SPHmass_cgs_low_overlap  = SPHmass_o[indices_low]*weight_low*SPHmasstocgs   ##Overlapping particles in lower box 
                        SPHmass_cgs_up_overlap = SPHmass_o_up[indices_up]*weight_up*SPHmasstocgs ##Overlapping particles in higher box
                        SPHmass_cgs_up_nonover2 = SPHmass_o_up[rest_indices_up2]*SPHmasstocgs  ##Non-overlapping particles in higher box
                        SPHrho_up_nonover1 = SPHrho_up[rest_indices_up1]###density
                        SPHrho_low_overlap = SPHrho_low[indices_low]*weight_low
                        SPHrho_up_overlap = SPHrho_up[indices_up]*weight_up###density
                        SPHrho_up_nonover2 = SPHrho_up[rest_indices_up1]
                        f_e_up_nonover1 = f_e_up[rest_indices_up1] 
                        f_e_low_overlap  = f_e[indices_low] 
                        f_e_up_overlap  = f_e_up[indices_up]
                        f_e_up_nonover2  = f_e_up[rest_indices_up2]  
                        f_HI_up_nonover1 = f_HI_up[rest_indices_up1] 
                        f_HI_low_overlap  = f_HI[indices_low] 
                        f_HI_up_overlap  = f_HI_up[indices_up]
                        f_HI_up_nonover2  = f_HI_up[rest_indices_up2]  
                        #f_nHII_up_nonover1 = f_nHII_up[rest_indices_up1] 
                        #f_nHII_low_overlap  = f_nHII[indices_low] 
                        #f_nHII_up_overlap  = f_nHII_up[indices_up]
                        #f_nHII_up_nonover2  = f_nHII_up[rest_indices_up2]
                        #f_nHeII_up_nonover1 = f_nHeII_up[rest_indices_up1] 
                        #f_nHeII_low_overlap  = f_nHeII[indices_low] 
                        #f_nHeII_up_overlap  = f_nHeII_up[indices_up]
                        #f_nHeII_up_nonover2  = f_nHeII_up[rest_indices_up2]  
                        #f_nHeIII_up_nonover1 = f_nHeIII_up[rest_indices_up1] 
                        #f_nHeIII_low_overlap  = f_nHeIII[indices_low] 
                        #f_nHeIII_up_overlap  = f_nHeIII_up[indices_up]
                        #f_nHeIII_up_nonover2  = f_nHeIII_up[rest_indices_up2]  
                        Smoothlen_up_nonover1 = Smoothlen_up[rest_indices_up1] 
                        Smoothlen_low_overlap = Smoothlen[indices_low]
                        Smoothlen_up_overlap = Smoothlen_up[indices_up]
                        Smoothlen_up_nonover2 = Smoothlen_up[rest_indices_up2]
                        sphpos_joint = np.concatenate((sphpos_up_nonover1, sphpos_low_overlap, sphpos_up_overlap, sphpos_up_nonover2), axis=0)
                        SPHmass_cgs_joint = np.concatenate((SPHmass_cgs_up_nonover1, SPHmass_cgs_low_overlap, SPHmass_cgs_up_overlap, SPHmass_cgs_up_nonover2), axis=0)
                        SPHrho_joint = np.concatenate((SPHrho_up_nonover1, SPHrho_low_overlap, SPHrho_low_overlap, SPHrho_up_nonover2), axis=0)
                        f_e_joint = np.concatenate((f_e_up_nonover1,  f_e_low_overlap, f_e_up_overlap, f_e_up_nonover2), axis=0)
                        f_HI_joint = np.concatenate((f_HI_up_nonover1,  f_HI_low_overlap, f_HI_up_overlap, f_HI_up_nonover2), axis=0)
                        #f_nHII_joint = np.concatenate((f_nHII_up_nonover1,  f_nHII_low_overlap, f_nHII_up_overlap, f_nHII_up_nonover2), axis=0)
                        #f_nHeII_joint = np.concatenate((f_nHeII_up_nonover1,  f_nHeII_low_overlap, f_nHeII_up_overlap, f_nHeII_up_nonover2), axis=0)
                        #f_nHeIII_joint = np.concatenate((f_nHeIII_up_nonover1,  f_nHeIII_low_overlap, f_nHeIII_up_overlap, f_nHeIII_up_nonover2), axis=0)
                        Smoothlen_joint = np.concatenate((Smoothlen_up_nonover1,  Smoothlen_low_overlap, Smoothlen_up_overlap, Smoothlen_up_nonover2), axis=0)
                    #if (xmax > Lbox) or (xmin < 0):
                        print(f"Rank: {rank}: finish joint for  imax >= imin")
                        sys.stdout.flush()
                    else:
                        # 检查 random_num_0_2 和 imax 的值
                        print( "LC_length_total1: ", LC_length_total,  "LC_length1",  LC_length)
                        sys.stdout.flush()
                        print("random_num_0_2:", random_num_0_2)
                        sys.stdout.flush()
                        print("imax:", imax)
                        sys.stdout.flush()
                        print("imin:", imin)
                        sys.stdout.flush()
                        # 检查 sphpos 数组的维度和内容
                        print("sphpos shape:", sphpos.shape)
                        sys.stdout.flush()
                        print("sphpos_up.shape:", sphpos_up.shape)
                        sys.stdout.flush()
                        print("sphpos:", sphpos)
                        sys.stdout.flush()
                        print("index length: ", len((sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)))
                        sys.stdout.flush()
                        print("index_selected length: ", len(sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)]))
                        sys.stdout.flush()
                        print(f"rank {rank}: kdtree_search",  kdtree_low.query_ball_point(sphpos[(sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= imax)], r=0))
                        sys.stdout.flush()
                        # 确保 random_num_0_2 和 imax 在合理范围内
                        if random_num_0_2 >= 0 and random_num_0_2 < sphpos.shape[1]:
                            print("random_num_0_2 is within valid range")
                            sys.stdout.flush()
                        else:
                            print("random_num_0_2 is out of valid range")
                            sys.stdout.flush()
                        #使用safe_query_ball_point进行查询
                        indices_low1 = safe_query_ball_point(kdtree_low, sphpos[((sphpos[:, random_num_0_2] >= 0) & (sphpos[:, random_num_0_2] <= imax))])
                        indices_low2 = safe_query_ball_point(kdtree_low, sphpos[((sphpos[:, random_num_0_2] >= imin) & (sphpos[:, random_num_0_2] <= Lbox))])
                        indices_up1 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= 0) & (sphpos_up[:, random_num_0_2] <= imax)])
                        indices_up2 = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= imin) & (sphpos_up[:, random_num_0_2] <= Lbox)])

                        # 展平返回的列表
                        indices_low1 = [item for sublist in indices_low1 for item in sublist]
                        indices_low2 = [item for sublist in indices_low2 for item in sublist]
                        indices_up1 = [item for sublist in indices_up1 for item in sublist]
                        indices_up2 = [item for sublist in indices_up2 for item in sublist]

                        # 计算权重
                        weight_up1 = (imax - sphX_up[indices_up1]) / overlap_range if indices_up1 else []
                        weight_low1 = (1.0 - (imax - sphX[indices_low1])) / overlap_range if indices_low1 else []
                        weight_up2 = (sphX_up[indices_up2] - imin) / overlap_range if indices_up2 else []
                        weight_low2= (1.0 - (imax - sphX[indices_low2])) / overlap_range if indices_low2 else []

                        # 对于rest_indices_up也进行相应处理
                        rest_indices_up = safe_query_ball_point(kdtree_up, sphpos_up[(sphpos_up[:, random_num_0_2] >= imax) & (sphpos_up[:, random_num_0_2] <= imin)])
                        rest_indices_up = [item for sublist in rest_indices_up for item in sublist] 
                        sphpos_low_overlap1 = sphpos[indices_low1] ##choose the position of the two BOXes 
                        sphpos_up_overlap1 = sphpos_up[indices_up1]
                        sphpos_low_overlap2 = sphpos[indices_low2] ##choose the position of the two BOXes 
                        sphpos_up_overlap2 = sphpos_up[indices_up2]
                        sphpos_up_nonover = sphpos_up[rest_indices_up]
                        SPHmass_cgs_low_overlap1  = SPHmass_o[indices_low1]*weight_low1*SPHmasstocgs   ##Overlapping particles in lower box 
                        SPHmass_cgs_up_overlap1 = SPHmass_o_up[indices_up1]*weight_up1*SPHmasstocgs ##Overlapping particles in higher box
                        SPHmass_cgs_low_overlap2  = SPHmass_o[indices_low2]*weight_low2*SPHmasstocgs   ##Overlapping particles in lower box 
                        SPHmass_cgs_up_overlap2 = SPHmass_o_up[indices_up2]*weight_up2*SPHmasstocgs ##Overlapping particles in higher box
                        SPHmass_cgs_up_nonover = SPHmass_o_up[rest_indices_up]*SPHmasstocgs  ##Non-overlapping particles in higher box
                        SPHrho_low_overlap1 = SPHrho_low[indices_low1]*weight_low1###density
                        SPHrho_up_overlap1 = SPHrho_up[indices_up1]*weight_up1###density
                        SPHrho_low_overlap2 = SPHrho_low[indices_low2]*weight_low2###density
                        SPHrho_up_overlap2 = SPHrho_up[indices_up2]*weight_up2###density
                        SPHrho_up_nonover = SPHrho_up[rest_indices_up]
                        f_e_low_overlap1 = f_e[indices_low1] 
                        f_e_up_overlap1  = f_e_up[indices_up1] 
                        f_e_low_overlap2 = f_e[indices_low2]
                        f_e_up_overlap2 = f_e_up[indices_up2]
                        f_e_up_nonover  = f_e_up[rest_indices_up]
                        #############HI##############
                        f_HI_low_overlap1 = f_HI[indices_low1] 
                        f_HI_up_overlap1  = f_HI_up[indices_up1] 
                        f_HI_low_overlap2 = f_HI[indices_low2]
                        f_HI_up_overlap2 = f_HI_up[indices_up2]
                        f_HI_up_nonover  = f_HI_up[rest_indices_up]
                        #f_nHII_low_overlap1 = f_nHII[indices_low1] 
                        #f_nHII_up_overlap1  = f_nHII_up[indices_up1] 
                        #f_nHII_low_overlap2 = f_nHII[indices_low2]
                        #f_nHII_up_overlap2 = f_nHII_up[indices_up2]
                        #f_nHII_up_nonover  = f_nHII_up[rest_indices_up]
                        #f_nHeII_low_overlap1 = f_nHeII[indices_low1] 
                        #f_nHeII_up_overlap1  = f_nHeII_up[indices_up1] 
                        #f_nHeII_low_overlap2 = f_nHeII[indices_low2]
                        #f_nHeII_up_overlap2 = f_nHeII_up[indices_up2]
                        #f_nHeII_up_nonover  = f_nHeII_up[rest_indices_up]
                        #f_nHeIII_low_overlap1 = f_nHeIII[indices_low1] 
                        #f_nHeIII_up_overlap1  = f_nHeIII_up[indices_up1] 
                        #f_nHeIII_low_overlap2 = f_nHeIII[indices_low2]
                        #f_nHeIII_up_overlap2 = f_nHeIII_up[indices_up2]
                        #f_nHeIII_up_nonover  = f_nHeIII_up[rest_indices_up]
                        Smoothlen_low_overlap1 = Smoothlen[indices_low1] 
                        Smoothlen_up_overlap1 = Smoothlen_up[indices_up1]
                        Smoothlen_low_overlap2 = Smoothlen[indices_low2]
                        Smoothlen_up_overlap2 = Smoothlen_up[indices_up2]
                        Smoothlen_up_nonover = Smoothlen_up[rest_indices_up] 
                        sphpos_joint = np.concatenate((sphpos_low_overlap1, sphpos_up_overlap1, sphpos_up_nonover, sphpos_low_overlap2, sphpos_up_overlap2), axis=0)
                        SPHmass_cgs_joint= np.concatenate((SPHmass_cgs_low_overlap1, SPHmass_cgs_up_overlap1, SPHmass_cgs_up_nonover, SPHmass_cgs_low_overlap2, SPHmass_cgs_up_overlap2), axis=0)
                        SPHrho_joint = np.concatenate((SPHrho_low_overlap1, SPHrho_up_overlap1, SPHrho_up_nonover, SPHrho_low_overlap2, SPHrho_up_overlap2), axis=0)
                        #f_nHII_joint = np.concatenate((f_nHII_low_overlap1, f_nHII_up_overlap1, f_nHII_up_nonover, f_nHII_low_overlap2, f_nHII_up_overlap2), axis=0)
                        #f_nHeII_joint = np.concatenate((f_nHeII_low_overlap1, f_nHeII_up_overlap1, f_nHeII_up_nonover, f_nHeII_low_overlap2, f_nHeII_up_overlap2), axis=0)
                        #f_nHeIII_joint = np.concatenate((f_nHeIII_low_overlap1, f_nHeIII_up_overlap1, f_nHeIII_up_nonover, f_nHeIII_low_overlap2, f_nHeIII_up_overlap2), axis=0)
                        f_e_joint = np.concatenate((f_e_low_overlap1, f_e_up_overlap1, f_e_up_nonover, f_e_low_overlap2, f_e_up_overlap2), axis=0)
                        f_HI_joint = np.concatenate((f_HI_low_overlap1, f_HI_up_overlap1, f_HI_up_nonover, f_HI_low_overlap2, f_HI_up_overlap2), axis=0)
                        Smoothlen_joint = np.concatenate((Smoothlen_low_overlap1, Smoothlen_up_overlap1, Smoothlen_up_nonover, Smoothlen_low_overlap2, Smoothlen_up_overlap2), axis=0)
                        print(f"Rank: {rank}: finish joint for  imax >= imin")
                        sys.stdout.flush()
                    #sphpos_joint_tot.append(sphpos_joint)
                    #SPHmass_cgs_joint_tot.append(SPHmass_cgs_joint)
                    #SPHrho_joint_tot.append(SPHrho_joint)
                    #f_e_joint_tot.append(f_e_joint)
                    #f_HI_joint_tot.append(f_HI_joint)
                    #f_nHII_joint_tot.append(f_nHII_joint)
                    #f_nHeII_joint_tot.append(f_nHeII_joint)
                    #f_nHeIII_joint_tot.append(f_nHeIII_joint)
                    #Smoothlen_joint_tot.append(Smoothlen_joint)
                    #print("sphpos_joint_tot", sphpos_joint_tot)
                    print(f"Rank: {rank}: finish joint")
                    sys.stdout.flush()
                    total, used, free = get_free_memory()
                    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                    sys.stdout.flush()
                    LC_shifted = np.array([Bin_centers_pos+x for x in LC_origin])
                    # Apply periodic boundary conditions to the x and y coordinates
                    LC_shifted[:, :, 0] %= Lbox
                    LC_shifted[:, :, 1] %= Lbox
                    LC_shifted[:, :, 2] %= Lbox
                    if ii == 0:
                        LC_1000_1 = LC_shifted
                    # Apply wrap-around for x and y coordinates that are less than 0
                    LC_shifted[:, :, 0] += Lbox * (LC_shifted[:, :, 0] < 0)
                    LC_shifted[:, :, 1] += Lbox * (LC_shifted[:, :, 1] < 0)
                    LC_shifted[:, :, 2] += Lbox * (LC_shifted[:, :, 2] < 0)

                    #################### 大尺度结构#################
                    z_list = np.array([output1 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #redshift
                    a_list = np.array([output2 for output1, output2 in map(find_redshift_and_scale_factor, Bin_edges_shifted)]) #scale factor
                    dz = np.zeros(len(z_list))
                    dz =  z_list[1:] - z_list[:-1]
                    z_list_tot.append(z_list)
                    a_list_tot.append(a_list)
                    dz_tot.append(z_list[1:] - z_list[:-1])

                    comm = MPI.COMM_WORLD
                    rank = comm.Get_rank()
                    size = comm.Get_size()

                    total_tasks = LC_num
                    tasks_per_process = total_tasks // work_size
                    start_task = rank * tasks_per_process
                    if rank == work_size - 1:  # Last rank
                        end_task = total_tasks
                    else:
                        end_task = start_task + tasks_per_process
                    results_ne = []
                    results_nHI = []

                    # 分配任务给每个进程
                    for task in range(start_task, end_task):
                        k = task // n_bins
                        i = task % n_bins
                        result_ne = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos_joint, h_smooth_max, Lbox, SPHmass_cgs_joint, f_e_joint, mp, Smoothlen_joint)
                        result_nHI = calc_ne_LC_shifted_no_Ion(k, i, LC_shifted, sphpos_joint, h_smooth_max, Lbox, SPHmass_cgs_joint, f_HI_joint, mp, Smoothlen_joint)
                        results_ne.append(result_ne)
                        results_nHI.append(result_nHI)
                    # 汇总所有结果
                    gathered_results_ne = comm.gather(results_ne, root=0)
                    gathered_results_nHI = comm.gather(results_nHI, root=0)
                    #comm.Barrier()
                    if rank == 0:  # 主进程
                        gathered_results_ne = [result for result in gathered_results_ne if result is not None]
                        gathered_results_nHI = [result for result in gathered_results_nHI if result is not None]
                        print(f"gathered_results:{gathered_results_ne}")
                        sys.stdout.flush()
                        ne_LC_shifted = np.zeros((LC_num, n_bins))
                        idx = 0  # 追踪当前处理的k
                        for proc_results1, proc_results2 in zip(gathered_results_ne, gathered_results_nHI):  # 对于每个进程的结果
                            for LC_results1, LC_results2 in zip(proc_results, proc_results2):  # 对于每个LC的结果
                                for i in range(n_bins):
                                    ne_LC_shifted[idx][i] = LC_results1[i]
                                    nHI_LC_shifted[idx][i] = LC_results2[i]
                                idx += 1
                        for i in range(LC_num):
                            for j in range(DM_IGM_num-1)s:
                                if len(DM_IGM_LC_tot) == 0:
                                    DM_IGM_LC[i][0] = c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                    DHI_IGM_LC[i][0] = c/H_0*nHI_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                else:
                                    DM_IGM_LC[i][0] = DM_IGM_LC_tot[len(DM_IGM_LC_tot)-1][i][-1] +  c/H_0*ne_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                    DHI_IGM_LC[i][0] = DHI_IGM_LC_tot[len(DHI_IGM_LC_tot)-1][i][-1] +  c/H_0*nHI_LC_shifted[i][0]*(1+z_list[0])*dz[0]/np.sqrt(Omega_0*(1+z_list[0])**3+Omega_Lambda)*1e6
                                DM_IGM_LC[i][j+1] = DM_IGM_LC[i][j] + c/H_0*ne_LC_shifted[i][j+1]*(1+z_list[j+1])*dz[j+1]/np.sqrt(Omega_0*(1+z_list[j+1])**3+Omega_Lambda)*1e6
                                DHI_IGM_LC[i][j+1] = DHI_IGM_LC[i][j] + c/H_0*nHI_LC_shifted[i][j+1]*(1+z_list[j+1])*dz[j+1]/np.sqrt(Omega_0*(1+z_list[j+1])**3+Omega_Lambda)*1e6
                        #print(f"DM_IGM_LC:{DM_IGM_LC}")
                        #sys.stdout.flush()
                        ne_LC_shifted_tot.append(copy.copy(ne_LC_shifted))
                        DM_IGM_LC_tot.append(copy.copy(DM_IGM_LC))
                        nHI_LC_shifted_tot.append(copy.copy(nHI_LC_shifted))
                        DHI_IGM_LC_tot.append(copy.copy(DHI_IGM_LC))
                        total, used, free = get_free_memory()
                        print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                        sys.stdout.flush()
                    X_Bound_shift += L/(m*(random_num_0_2 != 0) + np.sign(m)*(random_num_0_2 == 0))
                    Y_Bound_shift += L/(n*(random_num_0_2 != 1) + np.sign(n)*(random_num_0_2 == 1))
                    Z_Bound_shift += L/(o*(random_num_0_2 != 2) + np.sign(o)*(random_num_0_2 == 2))
                    print("m,n,o, LOS = ", m, n, o, LOS)
                    sys.stdout.flush()
                    print("z_low: ", z_low, "z_up: ", z_up, "z_temp: ", z_temp)
                    sys.stdout.flush()
                    print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total, "LC_length",  LC_length)
                    sys.stdout.flush()
                    print("Before update: LC_length_total =", LC_length_total)
                    sys.stdout.flush()
                    print("LC_length =", LC_length)
                    sys.stdout.flush()
                    LC_length_total +=  LC_length
                    print("After update: LC_length_total =", LC_length_total)
                    print("LC_length =", LC_length)
                    sys.stdout.flush()
                    D_C_up = comoving_distance(z_up)
                    D_C = comoving_distance(z_temp)
                    if rank == 0:
                        print("D_C_up: ", D_C_up, "DC: ", D_C , "LC_length_total: ", LC_length_total,  "LC_length: ", LC_length)
                        sys.stdout.flush()
                    z_temp,_ = find_redshift_and_scale_factor(LC_length_total)
                    z_temp = comm.bcast(z_temp if rank == 0 else None, root=0)
                    D_C = comoving_distance(z_temp)
                    sys.stdout.flush()
                    z_temp_tot.append(z_temp)
                    print('#######################')
                    #print("Bound = ", X_Bound_shift,Y_Bound_shift,Z_Bound_shift )
                    #print("m,n,o = ", m,n,o)
                    #print("u3 = ", u3)
                    print("random_0_2", random_num_0_2)
                    print("z_low: ", z_low, "z_up: ", z_up, "z_temp_update: ", z_temp)
                    print("D_C_up: ", D_C_up, "DC_update: ", D_C , "LC_length_total_update: ", LC_length_total )
                    sys.stdout.flush()  
                    #print("ne_LC_shifted", ne_LC_shifted)
                    #print("ne = ", ne_LC_shifted)
                    #print("LC_shifted = ", LC_shifted)
                # print(" ne_LC_shifted_tot =",  ne_LC_shifted_tot)
                    index_z += 1
                    total, used, free = get_free_memory()
                    print(f"Rank: {rank}, Total: {total}MB, Used: {used}MB, Free: {free}MB")
                    sys.stdout.flush()
                if rank == 0:         
                    ne_LC_shifted_tot_stack = np.stack(ne_LC_shifted_tot)
                    nHI_LC_shifted_tot_stack = np.stack(nHI_LC_shifted_tot)
                    DM_IGM_LC_tot_stack = np.stack(DM_IGM_LC_tot)
                    DHI_IGM_LC_tot_stack = np.stack(DHI_IGM_LC_tot)
                    z_list_tot_a = np.array(z_list_tot)
                    a_list_tot_a = np.array(a_list_tot)
                    Box_num = ne_LC_shifted_tot_stack.shape[0]
                    Bin_centers_shifted_tot_a = np.array(Bin_centers_shifted_tot)
                    dz_tot_a = np.array(dz_tot)
                    print(f"np.shape(Bin_centers_shifted_tot): {np.shape(Bin_centers_shifted_tot)}")
                    sys.stdout.flush()
                    print(f"ne_LC_shifted_tot_stack: {ne_LC_shifted_tot_stack}")
                    sys.stdout.flush()
                    print(f"nHI_LC_shifted_tot_stack: {nHI_LC_shifted_tot_stack}")
                    sys.stdout.flush()
                    print(f"DM_IGM_LC_tot_stack: {DM_IGM_LC_tot_stack}")
                    sys.stdout.flush()
                    print(f"z_list_tot_a: {z_list_tot_a}")
                    sys.stdout.flush()
                if (z_temp >= z_max):
                    print("break")
                    sys.stdout.flush()
                    break
            else:
                work_rank = rank - work_size
                #z_temp = 0 
                #z_up = 0
                print("Rank {}: Start the DM calucalte part of{}".format(rank, snapfile[ii][0]))
                sys.stdout.flush()
                z_temp = comm.bcast(None, root=0)
                z_up = comm.bcast(None, root=0)
                print(f"rank: {rank}, z_max: {z_max}")
                sys.stdout.flush()
                print(f"rank: {rank}, z_up :{z_up}")
                sys.stdout.flush()
                print(f"rank: {rank}, z_temp: {z_temp}")
                sys.stdout.flush()
                data0 = recv_from_storage_ii(ii, is_work_rank, is_storage_rank)
                print(f"data0: {data0}")
                sys.stdout.flush()
                while (z_temp < z_up): 
                    print(f"rank: {rank}, z_up_cir:{z_up}")
                    sys.stdout.flush()
                    print(f"rank: {rank}, z_temp_cir: {z_temp}")
                    sys.stdout.flush()
                    print(f"rank {rank}: is_storage_rank {is_storage_rank} and rank == (ii + work_size) : {rank == (ii + work_size)}")
                    sys.stdout.flush()
                    # 发送当前红移的数据
                    #data0 = recv_from_storage_ii(ii, is_work_rank, is_storage_rank)
                    random_num_0_2 = comm.bcast(None, root=0)
                    m = comm.bcast(None, root=0)
                    n = comm.bcast(None, root=0)
                    o = comm.bcast(None, root=0)
                    major_axis = comm.bcast(None, root=0)
                    print(f"m ,n, o: {m, n ,o}")
                    sys.stdout.flush()
                    print(f"rank: {rank}: Root: gather start.")
                    sys.stdout.flush()
                    comm.gather(None, root=0)
                    comm.gather(None, root=0)
                    print(f"rank: {rank}: Root: gather completed.")
                    sys.stdout.flush()
                    z_temp = comm.bcast(None, root=0)
                    print(f"rank: {rank}, z_temp_new: {z_temp}")
                    sys.stdout.flush()
                if (z_temp >= z_up) & (z_temp<z_max):
                    print(f"rank: {rank}, z_up_con :{z_up}")
                    sys.stdout.flush()
                    print(f"rank: {rank}, z_temp_con: {z_temp}")
                    sys.stdout.flush()
                    # 发送当前和下一个红移的数据
                    data1 = recv_from_storage_ii(ii+1, is_work_rank, is_storage_rank)
                    print(f"data1: {data1}")
                    sys.stdout.flush()
                    comm.gather(None, root=0)
                    comm.gather(None, root=0)
                    z_temp = comm.bcast(None, root=0)
                    print(f"rank: {rank}, z_temp_new: {z_temp}")
                    sys.stdout.flush()
                if z_temp >= z_max:
                    print(f"z_temp >= z_max: {z_temp >= z_max}")
                    sys.stdout.flush()
                    print("break")
                    sys.stdout.flush()
                    print(f"rank: {rank}, z_temp: {z_temp}")
                    sys.stdout.flush()
                    print(f"rank: {rank}, z_max: {z_max}")
                    sys.stdout.flush()
                    break
            comm.Barrier()
        print(f"rank: {rank}: Finish the DM_IGM calucalte part")
        sys.stdout.flush()
        print("#################################################")
        print("Start storing results")
        sys.stdout.flush()
        comm.Barrier()
        if rank == 0:  
            ne_LC_shifted_tot_stack = np.stack(ne_LC_shifted_tot)
            DM_IGM_LC_tot_stack = np.stack(DM_IGM_LC_tot)
            z_list_tot_a = np.array(z_list_tot)
            a_list_tot_a = np.array(a_list_tot)
            Box_num = ne_LC_shifted_tot_stack.shape[0]
            Bin_centers_shifted_tot_a = np.array(Bin_centers_shifted_tot)
            dz_tot_a = np.array(dz_tot)
            print(f"np.shape(Bin_centers_shifted_tot): {np.shape(Bin_centers_shifted_tot)}")
            sys.stdout.flush()
            print(f"ne_LC_shifted_tot_stack: {ne_LC_shifted_tot_stack}")
            sys.stdout.flush()
            print(f"DM_IGM_LC_tot_stack: {DM_IGM_LC_tot_stack}")
            sys.stdout.flush()
            print(f"z_list_tot_a: {z_list_tot_a}")
            sys.stdout.flush()
            filename = '/sqfs/work/hp230089/z6b340/results/Lyalpha_calculate_50_1000LC_stacking.hdf5'
            if os.path.exists(filename):
                os.remove(filename)
            f = h5py.File(filename, "w")
            # 在文件中创建数据集、组等等
            f.create_dataset('Distance', (Box_num, n_bins), data = Bin_centers_shifted_tot_a)
            f.create_dataset('Redshift', (Box_num, n_bins+1), data = z_list_tot_a)
            f.create_dataset('dz', (Box_num, n_bins), data = dz_tot_a)
            f.create_dataset('Scale_factor', (Box_num, n_bins+1), data = a_list_tot_a)
            #f.create_dataset('ne_HG', (nlos, n_bins), data = n_e_arr1)
            #f.create_dataset('DM_HG', (nlos, n_bins), data = DM_HG)
            x_bound_dset = f.create_dataset('X_Bound_shift', data=X_Bound_shift)
            y_bound_dset = f.create_dataset('Y_Bound_shift', data=Y_Bound_shift)
            z_bound_dset = f.create_dataset('Z_Bound_shift', data=Z_Bound_shift)    
            # 给数据集添加属性
            x_bound_dset.attrs['description'] = 'Shift in X boundary'
            y_bound_dset.attrs['description'] = 'Shift in Y boundary'
            z_bound_dset.attrs['description'] = 'Shift in Z boundary'
            dset = f.create_dataset('ne_IGM', (Box_num, LC_num, n_bins), data = ne_LC_shifted_tot_stack)
            #dset = f.create_dataset('ne_IGM_Ion', (Box_num, LC_num, n_bins), data = ne_LC_Ion_shifted_tot_stack )
            # 给数据集添加一个属性
            dset.attrs['Light_cone_number'] = str(LC_num)
            dset.attrs['Box_number'] = str(Box_num)
            #dset.attrs['LOS_bins'] = str(n_bins)
            dset1 = f.create_dataset('DM_IGM', (Box_num, LC_num, n_bins), data = DM_IGM_LC_tot_stack)
            dset1.attrs['Light_cone_number'] = str(LC_num)
            dset1.attrs['Box_number'] = str(Box_num)
            dset2 = f.create_dataset('nHI_IGM', (Box_num, LC_num, n_bins), data = nHI_LC_shifted_tot_stack)
            #dset = f.create_dataset('ne_IGM_Ion', (Box_num, LC_num, n_bins), data = ne_LC_Ion_shifted_tot_stack )
            # 给数据集添加一个属性
            dset2.attrs['Light_cone_number'] = str(LC_num)
            dset2.attrs['Box_number'] = str(Box_num)
            #dset.attrs['LOS_bins'] = str(n_bins)
            dset3 = f.create_dataset('DHI_IGM', (Box_num, LC_num, n_bins), data = DHI_IGM_LC_tot_stack)
            dset3.attrs['Light_cone_number'] = str(LC_num)
            dset3.attrs['Box_number'] = str(Box_num)
            #dset1.attrs['LOS_bins'] = str(n_bins)
            f.close()
            end_time = time.time()  # 记录程序结束时间
            run_time = end_time - start_time  # 计算程序运行时间，单位为秒
            print(f"程序总运行时间为：{run_time/3600:.2f}小时 ")
        print("Fnished all")
        sys.stdout.flush()
        pass
    except Exception as e:
        with open('Lyalphs_error.log', 'a') as f:
            f.write(str(e))
        raise  # Optional: re-raise the exception to stop the program

if __name__ == "__main__":
    main()