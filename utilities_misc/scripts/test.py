import os, shutil
import numpy as np
import matplotlib.pyplot as plt

# ---- 路径与磁盘空间助手（护栏） ----
SMALL_PREFIX = '/sqfs/work/'
BIG_PREFIX   = '/sqfs2/cmc/1/work/'

def _to_bigspace(p: str) -> str:
    return p.replace(SMALL_PREFIX, BIG_PREFIX)

def _ensure_dir_for(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def _has_space(dirpath: str, min_free_gb: float = 2.0) -> bool:
    total, used, free = shutil.disk_usage(dirpath)
    return (free / 1024**3) > min_free_gb



    for key, data_map in maps.items():
        try:
            fig, ax = plt.subplots()  # 创建新图和坐标轴
            log_map = np.log10(data_map + 1e-10)
            nonzero_vals = log_map[log_map > -10]  # 排除近似 log(0) 的区域
            if len(nonzero_vals) > 0:
                vmin = np.min(nonzero_vals)
                vmax = np.max(nonzero_vals)
            else:
                vmin, vmax = None, None  # 避免全为无效值时报错
            im = ax.imshow(log_map, cmap='viridis', origin='lower', extent=extent)
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label(f'log$_{{10}}$ {labels[key]}')
            cbar.ax.tick_params(labelsize=13)
            ax.set_title(rf'Halo {halo_index} (Mass: $10^{{{log_halomass:.1f}}}$ $\mathrm{{M}}_{{\odot}}$, {Lbox} Mpc, {AGN_info})')
            ax.set_xlabel('X [Mpc]')
            ax.set_ylabel('Y [Mpc]')
            ax.tick_params(labelsize=11)
            fig.savefig(f'{save_path}/{halo_index}_{Lbox}_{AGN_info}_{key}_map.png', dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"Plotting {key} failed: {e}")
        finally:
            plt.close(fig)
    for key, prof in profiles.items():
        try:
            fig, ax = plt.subplots()  # 创建新图和坐标轴
            ax.plot(prof['bin_centers'], prof['mean'], '-', label='Log Mean Curve')
            ax.plot(prof['bin_centers'], prof['median'], '--', label='Median Curve')
            ax.fill_between(prof['bin_centers'], prof['lower_bound'], prof['upper_bound'], color='gray', alpha=0.3, label='3-$\\sigma$ Error bands')
            ax.axvline(x=HaloRV, color='r', linestyle='--', label=f'HaloRV: {HaloRV:.1f} kpc')
            ax.set_xlabel('b [kpc]')
            ax.set_ylabel(f'{labels[key]} [{units[key]}]')
            ax.tick_params(labelsize=11)
            ax.legend(loc='best', fontsize='small')
            ax.set_yscale("log")
            fig.savefig(f'{save_path}/{halo_index}_{Lbox}_{AGN_info}_{key}_b_relation.png', dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"Plotting {key} failed: {e}")
        finally:
            plt.close(fig)