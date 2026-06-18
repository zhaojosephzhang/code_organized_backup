#!/bin/bash

# 定义源目录和目标目录
SRC_DIR="/sqfs/work/hp230089/z6b340/Data/L500N1024/"
DEST_DIR="/sqfs/work/hp240141/z6b340/Data/L500N1024/"

# 确保目标目录存在
mkdir -p "$DEST_DIR"

# 复制 snapshot_* 文件到目标目录
cp -r ${SRC_DIR}snapshot_* "$DEST_DIR"

# 检查复制是否成功
if [ $? -eq 0 ]; then
    echo "文件复制成功，正在清空源目录数据..."
    rm -rf ${SRC_DIR}*
    echo "源目录数据已清空。"
else
    echo "文件复制失败，未清空源目录数据！"
fi

