import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from matplotlib import ticker
from joblib import Parallel, delayed

# ==== 用户配置 ====
projection_axis = "X"  # 投影方向：X, Y, Z
level = 9               # 处理的 lv 层级
z_limit = 1.0           # 最低红移限制（只处理 z >= z_limit 的 projection）
input_root = Path("/sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output")
output_root = Path("/sqfs/work/hp240141/z6b340/L100N1024_Fiducial_v1/projection")

# 检查并创建输出目录
output_root.mkdir(parents=True, exist_ok=True)

# ==== 支持的物理量字段 ====
physical_fields = {
    "GasDensity": ("Gas Column Density", "[g/cm$^2$]"),
    "DMDensity": ("Dark Matter Column Density", "[g/cm$^2$]"),
    "StarDensity": ("Stellar Column Density", "[g/cm$^2$]"),
    "GasMetallicity": ("Gas Metallicity", "[Z/Z$_\odot$]"),
    "StarMetallicity": ("Stellar Metallicity", "[Z/Z$_\odot$]"),
    "Temperature": ("Temperature", "[K]"),
    "StarFormationRate": ("Star Formation Rate", "[M$_\odot$/yr/pc$^2$]")
}

# ==== 查找 projection 子目录 ====
all_dirs = sorted([d for d in input_root.iterdir() if d.is_dir() and d.name.startswith("projections_")])
projection_dirs = []
z_labels_all = []

for d in all_dirs:
    snapshot_match = d.name.split("_")[-1]
    files = sorted([f for f in d.glob(f"fullbox_lv{level}_{snapshot_match}.*.hdf5")])
    if not files:
        continue
    with h5py.File(files[0], 'r') as f:
        z = f["Header"].attrs.get("Redshift", -1)
        if z >= z_limit:
            projection_dirs.append(d)
            z_labels_all.append(round(z, 2))

if not projection_dirs:
    raise RuntimeError("没有找到满足红移条件的 projection 数据。")

sorted_pairs = sorted(zip(z_labels_all, projection_dirs), reverse=True)
z_labels_all, projection_dirs = zip(*sorted_pairs) if sorted_pairs else ([], [])

# ==== 单帧图像生成函数 ====
def process_single_snapshot(d, z):
    snapshot_match = d.name.split("_")[-1]
    files = sorted([f for f in d.glob(f"fullbox_lv{level}_{snapshot_match}.*.hdf5")])

    print(f"\n📂 处理 Snapshot: {snapshot_match}, Redshift z = {z}")
    combined_fields = {key: [] for key in physical_fields}
    pos_all = []

    for fpath in files:
        with h5py.File(fpath, 'r') as hdf:
            g = hdf.get("Pixel")
            if not g:
                continue
            pixel_pos = g.get("PixelPos")
            if pixel_pos is None:
                continue
            pos_all.append(pixel_pos[...])
            for key in physical_fields:
                dset = f"{key}{projection_axis}"
                if dset in g:
                    arr = g[dset][...]
                    to_cgs = g[dset].attrs.get("to_cgs", 1.0)
                    arr = arr * to_cgs
                    combined_fields[key].append(arr)

    images = {}
    if pos_all:
        pos = np.concatenate(pos_all)
        for key in physical_fields:
            if combined_fields[key]:
                values = np.concatenate(combined_fields[key])
                images[key] = (pos[:,0], pos[:,1], values, z)
    return images

# ==== 并行处理 ====
results = Parallel(n_jobs=-1)(delayed(process_single_snapshot)(d, z) for d, z in zip(projection_dirs, z_labels_all))

# ==== 分类存储 ====
frames = {key: [] for key in physical_fields}
z_labels = []
for result in results:
    for key in result:
        frames[key].append(result[key][0:3])
        if key == list(result.keys())[0]:
            z_labels.append(result[key][3])

# ==== 保存图像并生成动画 ====
for key, images in frames.items():
    field_dir = output_root / f"{key}_lv{level}_{projection_axis}_frames"
    field_dir.mkdir(parents=True, exist_ok=True)
    field_label, field_unit = physical_fields[key]

    for i, (x, y, val) in enumerate(images):
        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(x, y, c=val, s=0.1, cmap='plasma')
        cb = plt.colorbar(sc, ax=ax, format=ticker.FuncFormatter(
            lambda x, _: f"$10^{{{int(np.floor(np.log10(x)))}}}$" if np.isfinite(x) and x > 0 else ""
        ))
        cb.set_label(f"{field_label} {field_unit}")
        ax.set_title(f"{field_label} (z={z_labels[i]})")
        fig.savefig(field_dir / f"frame_{i:03d}.png", dpi=200)
        plt.close(fig)

    # ==== 动画绘制与保存 ====
    if not images:
        continue

    fig, ax = plt.subplots(figsize=(6,5))
    x, y, val = images[0]
    sc = ax.scatter(x, y, c=val, s=0.1, cmap='plasma', vmin=min(val), vmax=max(val))
    cb = plt.colorbar(sc, ax=ax, format=ticker.FuncFormatter(
        lambda x, _: f"$10^{{{int(np.floor(np.log10(x)))}}}$" if np.isfinite(x) and x > 0 else ""
    ))
    cb.set_label(f"{field_label} {field_unit}")
    z_text = ax.text(0.05, 0.95, f"z = {z_labels[0]}", transform=ax.transAxes, color='white', fontsize=12, ha='left', va='top', bbox=dict(facecolor='black', alpha=0.5))

    def update(i):
        x, y, val = images[i]
        sc.set_offsets(np.c_[x, y])
        sc.set_array(val)
        z_text.set_text(f"z = {z_labels[i]}")
        return [sc, z_text]

    ani = animation.FuncAnimation(fig, update, frames=len(images), interval=300, blit=True)

    field_output_dir = output_root / key
    field_output_dir.mkdir(parents=True, exist_ok=True)
    output_file = field_output_dir / f"{key}_lv{level}_{projection_axis}"
    from matplotlib.animation import PillowWriter, FFMpegWriter
    try:
        ani.save(output_file.with_suffix('.mp4'), writer=FFMpegWriter(fps=5))
    except FileNotFoundError:
        print("未检测到 ffmpeg，自动改为 gif 输出")
        ani.save(output_file.with_suffix('.gif'), writer=PillowWriter(fps=5))
    plt.close(fig)

print("动画生成完毕！")
