#!/bin/bash

# === 设置路径 ===
SRC_BASE="/sqfs/work/hp240141/z6b340/Data"
DST_BASE="/sqfs/work/hp240141/CROCODILE_v2"
LOG_DIR="$HOME/rsync_logs"
mkdir -p "$LOG_DIR"

# === 要迁移的模拟目录列表 ===
DIRS=(
  
  #"L100N1024_NoFBNoBH"
  #L100N1024_SNonly"
  L100N1024_NoSNGalWind
)

# === rsync 参数 ===
RSYNC_OPTS="-avhP"

echo "🚚 开始迁移并删除原始数据..."
echo "源目录: $SRC_BASE"
echo "目标目录: $DST_BASE"
echo

for DIR in "${DIRS[@]}"; do
    SRC="$SRC_BASE/$DIR"
    DST="$DST_BASE/"
    LOG_FILE="$LOG_DIR/rsync_${DIR}_$(date +%Y%m%d_%H%M%S).log"

    echo "📦 正在迁移: $DIR"
    
    if [ ! -d "$SRC" ]; then
        echo "⚠️ 目录不存在: $SRC，跳过..."
        continue
    fi

    echo "日志文件: $LOG_FILE"

    # 使用 rsync 迁移数据
    rsync $RSYNC_OPTS "$SRC" "$DST" | tee "$LOG_FILE"

    # 检查 rsync 是否成功
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        echo "✅ $DIR 迁移成功，准备删除源目录..."
        rm -rf "$SRC"
        if [ $? -eq 0 ]; then
            echo "🗑️ 源目录 $SRC 已删除。"
        else
            echo "⚠️ 无法删除 $SRC，请手动检查权限。"
        fi
    else
        echo "❌ $DIR 迁移失败，请检查日志: $LOG_FILE"
    fi

    echo
done

echo "🎉 所有模拟数据迁移完成。"

