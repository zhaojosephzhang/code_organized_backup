#!/bin/bash

# 定义源目录和目标目录
source_dir="/sqfs/work/hp240141/CROCODILE_v2/L100N1024_Fiducial/output"
target_dir="/sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v2/output"

# 遍历所有 snapdir_0* 目录
for i in "$source_dir"/snapdir_0*; do
    dir=${i##*/}          # 提取目录名
    dir_num=${dir##*_}    # 提取编号部分

    # 检查编号是否等于 14
    #if [ "$dir_num" -eq 16 ] || [ "$dir_num" -eq 17 ] || [ "$dir_num" -eq 18 ]; then
        # 检查编号是否等于 16
    if [ "$dir_num" -eq 20 ]; then  # 注意空格
        echo "Copying $i to $target_dir"
        rsync -av "$i" "$target_dir/"
    fi
done
