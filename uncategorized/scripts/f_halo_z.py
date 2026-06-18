
from colossus.lss import mass_function
from scipy.interpolate import interp1d
import numpy as np
from scipy.integrate import quad
from math import pi
from joblib import Parallel, delayed, Memory
import time 
# Constants
# --- 设置 joblib 磁盘缓存目录 ---
memory = Memory(location='./sigma_cache_dir', verbose=0)
rho_c = 1.8788e-29  # g/cm^3
MpcTocm = 3.085677581e24
Msun = 1.989e33
rho_c_msun_mpc3 = rho_c * (MpcTocm ** 3) / Msun  # 单位：Msun/Mpc^3
def rho_b(z):
    return rho_c_msun_mpc3 * Omega_b * (1 + z)**3  # 单位：Msun / Mpc^3
def f_c(c):
    return np.log(1 + c) - c / (1 + c)

def normalize_rho0_mnfw(r_200, M_200, y0, alpha, cc, beta):
    c = cc * (M_200 / 1e14)**(-beta)

    # Trial profile with rho0 = 1
    def rho_trial(r):
        y = c * (r / r_200)
        return 1.0 / (y**(1 - alpha) * (y0 + y)**(2 + alpha))

    def mass_integrand(r):
        return 4 * np.pi * r**2 * rho_trial(r)

    M_integrated, _ = quad(mass_integrand, 0, r_200, limit=200)
    rho0 = M_200 / M_integrated
    return rho0

def raw_mnfw_profile(r, r_200, M_200, y0, alpha, cc, beta):
    c = cc * (M_200 / 1e14)**(-beta)
    y = c * (r / r_200)
    rho0 = normalize_rho0_mnfw(r_200, M_200, y0, alpha, cc, beta)
    return rho0 / (y**(1 - alpha) * (y0 + y)**(2 + alpha))


# --- 缓存 key 生成与缓存容器 ---
def make_sigma_key(M, y0, alpha, cc, beta, f_b):
    return (round(np.log10(M), 4), round(y0, 3), round(alpha, 3),
            round(cc, 3), round(beta, 3), round(f_b, 5))

sigma_cache = {}

def cached_sigma(M, params_dict):
    key = make_sigma_key(M, **params_dict)
    if key in sigma_cache:
        return sigma_cache[key]
    r_200 = (3 * M / (4 * np.pi * 200 * rho_c_msun_mpc3))**(1/3)
    def impact_integrand(b):
        return 2 * np.pi * b * Sigma_mNFW(b, r_200, M, **params_dict)
    sigma, _ = quad(impact_integrand, 0, r_200, limit=100, epsrel=5e-2)
    sigma_cache[key] = sigma
    return sigma

# --- Colossus HMF 包装函数 ---
def HMF_colossus(M, z, model='press74', mdef='vir'):
    return mass_function.massFunction(M, z, q_out='dndlnM', mdef=mdef, model=model)



def compute_projected_mass(M_200, r_200, y0, alpha, cc, beta, f_b):
    def integrand(b):
        sigma = Sigma_mNFW(b, r_200, M_200, y0, alpha, cc, beta, f_b)
        return 2 * pi * b * sigma
    result, _ = quad(integrand, 0, r_200, limit=200)
    return result


def HMF_colossus(M, z, model='press74', mdef='vir'):
    return mass_function.massFunction(M, z, q_out='dndlnM', mdef=mdef, model=model)
# 构建插值函数（log-log 插值更稳定）
HMF_sim_interp = interp1d(np.log(halo_masses_sim), np.log(hmf_sim),
                          kind='linear', bounds_error=False, fill_value=-np.inf)
def HMF_simulation(M):
    logM = np.log(M)
    return np.exp(HMF_sim_interp(logM))  # 返回 dndlnM
# 你的模拟数据，单位：Msun 和 Mpc^{-3}
halo_masses_sim = np.array([7.22923614e+08, 9.57345411e+08, 1.26778296e+09, 1.67888581e+09,
        2.22329662e+09, 2.94424303e+09, 3.89897010e+09, 5.16328567e+09,
        6.83757973e+09, 9.05479563e+09, 1.19909862e+10, 1.58792926e+10,
        2.10284567e+10, 2.78473356e+10, 3.68773664e+10, 4.88355571e+10,
        6.46714198e+10, 8.56423637e+10, 1.13413537e+11, 1.50190044e+11,
        1.98892035e+11, 2.63386579e+11, 3.48794711e+11, 4.61898061e+11,
        6.11677335e+11, 8.10025400e+11, 1.07269162e+12, 1.42053237e+12,
        1.88116714e+12, 2.49117154e+12, 3.29898152e+12, 4.36873933e+12,
        5.78538654e+12, 7.66140869e+12, 1.01457669e+13, 1.34357257e+13,
        1.77925165e+13, 2.35620800e+13, 3.12025347e+13, 4.13205529e+13,
        5.47195319e+13, 7.24633859e+13, 9.59610236e+13, 1.27078219e+14,
        1.68285761e+14, 2.22855635e+14, 2.95120833e+14, 3.90819403e+14,
        5.17550063e+14])  # 第一个 array，长度 N
hmf_sim = np.array([1.37762655e-01, 7.80876657e-02, 6.46701256e-02, 1.64046671e-01,
        3.16858729e-01, 7.86732166e-01, 7.93775130e-01, 5.77882146e-01,
        4.34587511e-01, 3.32640515e-01, 2.57805909e-01, 2.01302209e-01,
        1.56193108e-01, 1.17721671e-01, 9.00475504e-02, 6.81400565e-02,
        5.20880710e-02, 3.99148708e-02, 3.11547175e-02, 2.34362544e-02,
        1.83735684e-02, 1.43063543e-02, 1.08577550e-02, 8.81348221e-03,
        6.98608009e-03, 5.19423054e-03, 4.33741359e-03, 3.30994431e-03,
        2.55978507e-03, 2.18648308e-03, 1.67097081e-03, 1.23722945e-03,
        1.06302186e-03, 7.60825007e-04, 6.54167296e-04, 5.54620099e-04,
        3.59080961e-04, 3.16417877e-04, 2.20425937e-04, 1.77762852e-04,
        1.38655025e-04, 1.03102454e-04, 6.39946268e-05, 6.04393698e-05,
        3.55525704e-05, 2.13315423e-05, 2.48867993e-05, 1.06657711e-05,
        1.42210282e-05])         # 第二个 array，长度 N
def f_halo_intersect(z=1, model='press74', mdef='fof'):
    total_integral = 0
    for mass_range, params_dict in Parameters.items():          
        M_low, M_high = map(float, mass_range.split('-'))
        def integrand(M):
            r_200 = (3 * M / (4 * np.pi * 200 * rho_c_msun_mpc3))**(1/3)
            def impact_integrand(b):
                return 2 * np.pi * b * Sigma_mNFW(b, r_200, M, **params_dict)
            sigma, _ = quad(impact_integrand, 0, r_200)

            # 使用模拟数据或 colossus 模型
            if model == 'simulation':
                hmf_val = HMF_simulation(M)
            else:
                hmf_vals = np.array([HMF_colossus(M, z, model=model, mdef=mdef) for M in M_centers])

            return hmf_val * sigma

        integral, _ = quad(integrand, M_low, M_high, epsabs=0, epsrel=5e-2)
        total_integral += integral
    return total_integral / rho_b(z)


# --- 加速版 f_halo_intersect 主函数 ---
def f_halo_intersect_fast(z=1, model='press74', mdef='fof', Parameters=None):
    total_integral = 0
    for mass_range, params_dict in Parameters.items():
        M_low, M_high = map(float, mass_range.split('-'))
        M_vals = np.logspace(np.log10(M_low), np.log10(M_high), 30)
        M_centers = 0.5 * (M_vals[:-1] + M_vals[1:])

        sigma_vals = np.array([cached_sigma(M, params_dict) for M in M_centers])
        
        if model == 'simulation':
            hmf_vals = HMF_simulation(M_centers)
        else:
            hmf_vals = HMF_colossus(M_centers, z, model=model, mdef=mdef)

        subtotal = np.trapz(hmf_vals * sigma_vals, x=np.log(M_centers))
        total_integral += subtotal
    return total_integral / rho_b(z)

# --- 并行加速版 f_halo_intersect 主函数（使用磁盘缓存） ---
@memory.cache
def compute_sigma_single(M, params_tuple):
    y0, alpha, cc, beta, f_b = params_tuple
    params_dict = {'y0': y0, 'alpha': alpha, 'cc': cc, 'beta': beta, 'f_b': f_b}
    r_200 = (3 * M / (4 * np.pi * 200 * rho_c_msun_mpc3))**(1/3)
    b_vals = np.geomspace(1e-4, r_200, 100)
    sigma_vals = [Sigma_mNFW(b, r_200, M, **params_dict) for b in b_vals]
    return np.trapz(2 * np.pi * b_vals * sigma_vals, x=b_vals)

def f_halo_intersect_fast_paralell(z=1, model='press74', mdef='fof', Parameters=None):
    total_integral = 0
    for mass_range, params_dict in Parameters.items():
        M_low, M_high = map(float, mass_range.split('-'))
        M_vals = np.logspace(np.log10(M_low), np.log10(M_high), 30)
        M_centers = 0.5 * (M_vals[:-1] + M_vals[1:])
        param_tuple = tuple(params_dict.values())

        sigma_vals = Parallel(n_jobs=-1, backend='loky', verbose=1)(
            delayed(compute_sigma_single)(M, param_tuple)
            for M in M_centers
        )

        if model == 'simulation':
            hmf_vals = HMF_simulation(M_centers)
            hmf_vals *= (1 + z)**3 * h**3
        else:
            hmf_vals = HMF_colossus(M_centers, z, model=model, mdef=mdef)
            hmf_vals *= (1 + z)**3 * h**3

        subtotal = np.trapz(hmf_vals * sigma_vals, x=np.log(M_centers))
        total_integral += subtotal
    return total_integral / rho_b(z)