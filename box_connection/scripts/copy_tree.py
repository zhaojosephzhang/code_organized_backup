import os
import shutil
import glob
import sys
start_index=0
end_index=24
#source_directory = "/sqfs/work/hp230089/z6a801/shared_link/L50N512_fiducial/"
#source_directory = "/sqfs/work/hp230089/z6a801/shared_link/L100N512/"

source_directory = "/sqfs/work/hp240141/z6a801/share_links/CROCODILE/L25/fiducial-N128/"
source_directory =  "/sqfs/work/hp240141/z6a801/share_links/CROCODILE/L25/fiducial-N256/"
source_directory =   "/sqfs/work/hp240141/z6a801/share_links/CROCODILE/L25/fiducial-N512/"
source_directory =   "/sqfs/work/hp240141/z6b051/share_links/halo1858/output/"
source_directory =   "/sqfs/work/hp240141/z6b051/share_links/halo2612/output/"
source_directory =  "/sqfs/work/hp240141/z6a801/share_links/CROCODILE/L100/fiducial/"
source_directory =  "/sqfs/work/hp240141/z6a801/share_links/CROCODILE/L100/NoBH/"


#snapshot_dir_group = glob.glob(source_directory+ "fof_subhalo_tab_18*.hdf5")

#destination_directory = "/sqfs/work/hp230089/z6b340/Data/L50N512_fiducial/"
#destination_directory = "/sqfs/work/hp230089/z6b340/Data/L100N512/"
#destination_directory = "/sqfs/work/hp230089/z6b340/Data/L25/fiducial-N512/"
destination_directory = "/sqfs/work/hp230089/z6b340/Data/Zoom_in/halo2612/"
destination_directory = "/sqfs/work/hp230089/z6b340/Data/L100N512_fiducial/"
destination_directory = "/sqfs/work/hp230089/z6b340/Data/L100N512_noAGN/"
# 复制和粘贴每个目录
# 搜索snapdir_020和snapdir_015
snapshot_dir = glob.glob(source_directory+ "snapshot_17*")
#snapshot_dir = glob.glob(source_directory+ "snapdir_020")
#snapshot_dir_020 = glob.glob(os.path.join(source_directory, "snapdir_020"))
snapshot_dir_019 = glob.glob(os.path.join(source_directory, "snapdir_019"))
snapshot_dir_016 = glob.glob(os.path.join(source_directory, "snapdir_016"))
snapshot_dir_group = glob.glob(source_directory+ "groups_*")
# 合并搜索结果
#snapshot_dir = snapshot_dir_020 + snapshot_dir_018 + snapshot_dir_015
snapshot_dir = snapshot_dir_019 +snapshot_dir_016
print(snapshot_dir)
sys.stdout.flush()
# 搜索groups_*目录


# 复制和粘贴每个目录
for directory in snapshot_dir:
    dest_directory = os.path.join(destination_directory, os.path.basename(directory))
    print(dest_directory)
    # 检查目标目录是否存在
    if os.path.exists(dest_directory):
        # 检查目标目录是否为空
        if os.listdir(dest_directory):
            print(f"目录 {dest_directory} 中存在文件，将跳过复制。")
            sys.stdout.flush()
            continue
        else:
            # 删除目标目录
            shutil.rmtree(dest_directory)
    # 创建目标目录并复制文件
    try:
        shutil.copytree(directory, dest_directory)
    except Exception as e:
        print(f"Error copying directory {directory} to {dest_directory}: {e}")
        shutil.copy(directory, dest_directory)
    print(f"目录 {dest_directory} 已创建并复制文件。")
    sys.stdout.flush()

for directory in snapshot_dir_group:
    dest_directory = os.path.join(destination_directory, os.path.basename(directory))
    print(dest_directory)
    # 检查目标目录是否存在
    if os.path.exists(dest_directory):
        # 检查目标目录是否为空
        if os.listdir(dest_directory):
            print(f"目录 {dest_directory} 中存在文件，将跳过复制。")
            sys.stdout.flush()
            continue
        else:
            # 删除目标目录
            shutil.rmtree(dest_directory)
    # 创建目标目录并复制文件
    try:
        shutil.copytree(directory, dest_directory)
    except Exception as e:
        print(f"Error copying directory {directory} to {dest_directory}: {e}")
        shutil.copy(directory, dest_directory)
    print(f"目录 {dest_directory} 已创建并复制文件。")
    sys.stdout.flush()