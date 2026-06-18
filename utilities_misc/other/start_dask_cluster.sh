#!/bin/bash
# 启动 Dask 调度器
dask-scheduler --scheduler-file scheduler.json &

# 等待调度器启动
sleep 10

# 启动 Dask 工作节点
dask-worker --scheduler-file scheduler.json &
