from mpi4py import MPI
from joblib import Parallel, delayed
import os
import psutil
import threading

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

# 假设每个 MPI 进程应使用 30 个核心进行并行任务
n_jobs = 30

def task_function(i):
    # 获取当前进程和线程的信息
    pid = os.getpid()
    tid = threading.current_thread().ident
    process = psutil.Process(pid)
    
    try:
        # 获取当前线程绑定的CPU核心
        cpu_id = process.cpu_affinity()
    except AttributeError:
        cpu_id = "Unknown"

    print(f"这是MPI进程 {rank} 上的 CPU {tid}，绑定到 CPU 核心 {cpu_id}")
    return i * i

if __name__ == "__main__":
    data = range(100)
    print(f"这是MPI进程 {rank}")
    results = Parallel(n_jobs=n_jobs)(delayed(task_function)(i) for i in data)
    print(f"Process {rank} results: {results}")

