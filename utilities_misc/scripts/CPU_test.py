from mpi4py import MPI
from joblib import Parallel, delayed
import os
import threading
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

# 假设每个 MPI 进程应使用 30 个核心进行并行任务
n_jobs = 30

def task_function(i):
    # 获取当前进程和线程的信息
    tid = threading.current_thread().ident
    print(f"这是MPI进程 {rank} 上的 任务 {i}，线程ID {tid}")
    time.sleep(5)  # 添加延迟来模拟任务执行时间并便于观察并行性
    return i * i

if __name__ == "__main__":
    data = range(100)
    print(f"这是MPI进程 {rank}")
    results = Parallel(n_jobs=n_jobs)(delayed(task_function)(i) for i in data)
    print(f"Process {rank} results: {results}")
