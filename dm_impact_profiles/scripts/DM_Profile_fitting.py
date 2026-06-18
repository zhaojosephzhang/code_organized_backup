import numpy as np
import emcee
import matplotlib.pyplot as plt
import pickle
from multiprocessing import Pool
from tqdm import tqdm
import corner
import multiprocessing

# 定义常数
pi = np.pi
M_sun = 1.989e30  # kg
rho_c = 1e-26  # kg/m^3 (示例值)
MpcTocm = 3.086e24  # Mpc to cm
kpc_to_cm = 3.086e21  # kpc to cm

# 预计算常数以避免重复计算
M_sun_div_4pi = M_sun / (4 * pi)
three_div_200_rho_c = 3 / (200 * rho_c)
kpc_to_cm_cubed = kpc_to_cm**3

# 定义先验范围
log_M_200_min = np.log10(1e10)
log_M_200_max = np.log10(1e16)

# 定义NFW模型
def nfw(r, r_200, M_200, y0, alpha, cc, f_b=1):
    h = 0.674
    rho_c = 8.62 * 1e-30
    c = cc * (M_200 / (10**14 * h**-1))**(-0.11)
    y = c * (r / r_200)
    rho_0 = (200 * rho_c / 3) * c**3 / f_y(c)
    rho = f_b * rho_0 / (y * (1 + y)**2)
    return rho

def modified_nfw(r, r_200, M_200, y0, alpha, cc, f_b=1):
    h = 0.674
    rho_c = 8.62*1e-30
    c = cc*(M_200/(10**14*h**-1))**(-0.11)
    y = c*(r/r_200)
    rho_0 = (200*rho_c/3)*c**3/f_y(c)
    rho = f_b*rho_0/(y**(1-alpha)*(y0+y)**(2+alpha))
    return rho

def f_y(c):
    return np.log(1 + c) - c / (1 + c)

# 定义对数似然函数 (mNFW)
def lnlike_mnfw(theta, log_b, dm_data):
    log_M_200, y0, alpha, cc = theta
    M_200 = 10**log_M_200
    r_200 = (M_200 * three_div_200_rho_c * M_sun_div_4pi) ** (1.0 / 3) / MpcTocm
    b = 10**log_b
    r = b * r_200
    model = modified_nfw(r, r_200, M_200, y0, alpha, cc) / M_sun * kpc_to_cm_cubed
    
    chi2 = np.sum((dm_data - model) ** 2)
    
    return -0.5 * chi2

# 定义对数似然函数 (NFW)
def lnlike_nfw(theta, log_b, dm_data):
    log_M_200, cc = theta
    M_200 = 10**log_M_200
    r_200 = (M_200 * three_div_200_rho_c * M_sun_div_4pi) ** (1.0 / 3) / MpcTocm
    b = 10**log_b
    r = b * r_200
    model = nfw(r, r_200, M_200, 0, 1, cc) / M_sun * kpc_to_cm_cubed  # Fix y0=0 and alpha=1
    
    chi2 = np.sum((dm_data - model) ** 2)
    
    return -0.5 * chi2

# 定义先验概率函数
def lnprior_mnfw(theta, mass_range_key):
    log_M_200, y0, alpha, cc = theta
    M_200 = 10**log_M_200
    r_200 = (M_200 * three_div_200_rho_c * M_sun_div_4pi) ** (1.0 / 3) / MpcTocm
    log_M_200_min, log_M_200_max = get_mass_range(mass_range_key)
    if log_M_200_min < log_M_200 < log_M_200_max and 0 < y0 < 10 and 0 < alpha < 10 and 0 < cc < 100:
        return 0.0
    else:
        return -np.inf

def lnprior_nfw(theta, mass_range_key):
    log_M_200, cc = theta
    M_200 = 10**log_M_200
    r_200 = (M_200 * three_div_200_rho_c * M_sun_div_4pi) ** (1.0 / 3) / MpcTocm
    log_M_200_min, log_M_200_max = get_mass_range(mass_range_key)
    if log_M_200_min < log_M_200 < log_M_200_max and 0 < cc < 100:
        return 0.0
    else:
        return -np.inf

# 定义完整的概率函数
def lnprob_mnfw(theta, log_b, dm_data, mass_range_key):
    lp = lnprior_mnfw(theta, mass_range_key)
    if not np.isfinite(lp):
        return -np.inf
    return lp + lnlike_mnfw(theta, log_b, dm_data)

def lnprob_nfw(theta, log_b, dm_data, mass_range_key):
    lp = lnprior_nfw(theta, mass_range_key)
    if not np.isfinite(lp):
        return -np.inf
    return lp + lnlike_nfw(theta, log_b, dm_data)

# 获取质量区间的范围
def get_mass_range(mass_range_key):
    mass_range = mass_range_key.split('-')
    log_M_200_min = float(mass_range[0].replace('10^{', '').replace('}', ''))
    log_M_200_max = float(mass_range[1].replace('10^{', '').replace('}', ''))
    return log_M_200_min, log_M_200_max

def scientific_notation(value):
    """Convert a number to scientific notation for LaTeX."""
    exponent = int(np.log10(value))
    base = value / 10**exponent
    print(base)
    return r"$%.1f \times 10^{%d} M_{\odot}$" % (base, exponent)


# 计算每个样本的BIC
def bic(lnlike, theta, log_b, dm_data):
    k = len(theta)  # 参数个数
    lnlike_val = lnlike(theta, log_b, dm_data)
    return k * np.log(len(dm_data)) - 2 * lnlike_val


def initialize_pos(model, nwalkers, mass_range_key):
    log_M_200_min, log_M_200_max = get_mass_range(mass_range_key)

    if model == 'mnfw':
        param_ranges = [(log_M_200_min, log_M_200_max), (0, 10), (0, 10), (0, 100)]
    elif model == 'nfw':
        param_ranges = [(log_M_200_min, log_M_200_max), (0, 100)]
    else:
        raise ValueError("Unknown model type")

    ndim = len(param_ranges)
    pos = [[np.random.uniform(param_min, param_max) for param_min, param_max in param_ranges] for i in range(nwalkers)]
    return pos, ndim


# 并行计算
def fit_profile(profile_key, dm_data, b_data, log_b_data, mass_range_key, model='mnfw'):
    # 初始化参数
    if model == 'mnfw':
        ndim, nwalkers = 4, 1000
        lnprob = lnprob_mnfw
        lnlike = lnlike_mnfw
    else:
        ndim, nwalkers = 2, 1000
        lnprob = lnprob_nfw
        lnlike = lnlike_nfw

    # 初始化 mnfw 模型
    pos, ndim = initialize_pos(model, nwalkers, mass_range_key)
    #print("初始化位置：", pos)

    # 设置emcee的sampler
    num_cores = multiprocessing.cpu_count()
    print(f"Available CPU cores: {num_cores}")

    num_workers = num_cores // 2
    print(f"Using {num_workers} CPU cores for parallel processing")

    with Pool(num_workers) as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob, args=(log_b_data, dm_data, mass_range_key), pool=pool)
        sampler.run_mcmc(pos, 50000, progress=True)

    # 获取采样结果
    samples = sampler.chain[:, 10000:, :].reshape((-1, ndim))

    # 计算每个样本的BIC
    bic_values = np.array([bic(lnlike, sample, log_b_data, dm_data) for sample in samples])

    # 找到BIC最小的样本
    best_sample_index = np.argmin(bic_values)
    best_sample = samples[best_sample_index]

    # 绘制拟合结果
    if model == 'mnfw':
        best_fit_model = modified_nfw(10**log_b_data * (best_sample[0]*3*M_sun/(4*pi)/200/rho_c)**(1.0/3)/MpcTocm,
                                      (best_sample[0]*3*M_sun/(4*pi)/200/rho_c)**(1.0/3)/MpcTocm,
                                      best_sample[0], best_sample[1], best_sample[2], best_sample[3]) / M_sun * kpc_to_cm_cubed
    else:
        best_fit_model = nfw(10**log_b_data * (best_sample[0]*3*M_sun/(4*pi)/200/rho_c)**(1.0/3)/MpcTocm,
                             (best_sample[0]*3*M_sun/(4*pi)/200/rho_c)**(1.0/3)/MpcTocm,
                             best_sample[0], 0, 1, best_sample[1]) / M_sun * kpc_to_cm_cubed
    #best_sample[0]*3*M_sun/(4*pi)/200/rho_c)**(1.0/3)/MpcTocm
    return best_fit_model, best_sample, samples

# 读取数据
with open('log_mean_curve_DM_tot.pkl', 'rb') as f:
    log_mean_curve_DM_tot = pickle.load(f)

with open('formatted_key_tot.pkl', 'rb') as f:
    formatted_key_tot = pickle.load(f)

# 检查 formatted_key_tot 的结构
print(f"formatted_key_tot: {formatted_key_tot}")

Xbins_log_lin = []
Xbins_log = np.logspace(-2, 1, num=4)
# 计算每一份的大小
interval_sizes = np.diff(Xbins_log)
# 创建一个新的数组来存储均等分成5个bin的结果
Xbins_log_extended = []
for kk in range(len(Xbins_log) - 1):
    start_value = Xbins_log[kk]
    end_value = Xbins_log[kk + 1]
    interval_size = interval_sizes[kk]

    # 使用np.logspace来创建均等的log bin
    sub_bins = np.linspace(start_value, start_value + interval_size, num=6)
    Xbins_log_extended.extend(sub_bins[:-1])
Xbins = np.log10(np.array(Xbins_log_extended[0:12]))
Xpoints = (Xbins + np.roll(Xbins, -1))[0:-1] / 2

# 遍历不同的Box尺度
for box_key, profiles in log_mean_curve_DM_tot.items():
    plt.figure(figsize=(10, 6))
    plt.title(f"Box {box_key}")
    for i, (profile_key, dm_data) in enumerate(profiles.items()):
        b_data = np.power(10, Xpoints)  # 替换为你的b_data
        log_b_data = np.log10(b_data)  # 对横坐标进行对数转换

        # 获取质量区间
        mass_range_key = formatted_key_tot[box_key][i]

        # 绘制原数据点
        plt.scatter(10**log_b_data, dm_data, s=10, color='black', label='Data' if i == 0 else "")

        # 拟合 mNFW
        best_fit_model_mnfw, best_sample_mnfw, samples_mnfw = fit_profile(profile_key, dm_data, b_data, log_b_data, mass_range_key, model='mnfw')
        # 使用 scientific_notation 函数来转换 M_200 的表示
        m_200_label_mnfw = scientific_notation(10**best_sample_mnfw[0])
        # 确认 profile_key 和 box_key 是有效的索引
        if i >= len(formatted_key_tot[box_key]):
            print(f"Warning: profile_key {profile_key} not found in formatted_key_tot[{box_key}]")
            continue

        # 绘制拟合结果 mNFW
        plt.plot(10**log_b_data, best_fit_model_mnfw, label=f'${formatted_key_tot[box_key][i]} M_{{\odot}}$ (mNFW), $M_{{200}}$ = {m_200_label_mnfw}')
        # 拟合 NFW
        best_fit_model_nfw, best_sample_nfw, samples_nfw = fit_profile(profile_key, dm_data, b_data, log_b_data, mass_range_key, model='nfw')
        m_200_label_nfw = scientific_notation(10**best_sample_nfw[0])
        # 绘制拟合结果 NFW
        plt.plot(10**log_b_data, best_fit_model_nfw, linestyle='--', label=f'${formatted_key_tot[box_key][i]} M_{{\odot}}$  (NFW), $M_{{200}}$ = {m_200_label_nfw}')

        # 绘制 mNFW 参数角图
        fig_mnfw = corner.corner(samples_mnfw, labels=[r"$\log_{10} M_{200}$", r"$y_0$", r"$\alpha$", r"$c_c$"],
                                 truths=best_sample_mnfw)
        fig_mnfw.suptitle(f'Corner plot for mNFW fit: {formatted_key_tot[box_key][i]}')
        fig_mnfw.savefig(f"corner_plot_mnfw_{box_key}_{i}.png")
        plt.close(fig_mnfw)

        # 绘制 NFW 参数角图
        fig_nfw = corner.corner(samples_nfw, labels=[r"$\log_{10} M_{200}$", r"$c_c$"],
                                truths=best_sample_nfw)
        fig_nfw.suptitle(f'Corner plot for NFW fit: {formatted_key_tot[box_key][i]}')

        fig_nfw.savefig(f"corner_plot_nfw_{box_key}_{i}.png")
        plt.close(fig_nfw)

    plt.xlabel(r'$b/r_V$')
    plt.ylabel(r"log$_{10}$ $\rho_{\mathrm{DM}}$ [$M_{\odot}$ kpc$^{-3}$]")
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.savefig(f"fit_results_box_{box_key}.png", dpi=300)
    plt.show()
