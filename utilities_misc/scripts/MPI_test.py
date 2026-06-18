from mpi4py import MPI
import numpy as np
import sys

def generate_3d_coords(rank):
    """为每个进程生成一个数量不同的三维坐标矢量。"""
    np.random.seed(rank)  # 为了复现
    num_coords = 100 * (rank + 1)  # 这里为了示例，让每个进程生成不同数量的坐标
    return np.random.rand(num_coords, 3)

def main():
    comm = MPI.COMM_WORLD
    rank = comm.rank
    num_procs = comm.size
    storage_rank = 0  # 主进程作为储存进程
    
    if rank != storage_rank:
        data = generate_3d_coords(rank)
        data_length = np.array([data.shape[0]])
        
        # 首先发送数据的长度
        comm.Gather(data_length, None, root=storage_rank)
        
        # 发送实际的数据
        comm.Gatherv(sendbuf=data, recvbuf=None, root=storage_rank)
        
    else:  # 储存进程
        all_lengths = np.zeros(num_procs, dtype=np.int32)
        comm.Gather(None, all_lengths, root=storage_rank)
        
        total_length = np.sum(all_lengths)
        all_data = np.empty((total_length, 3), dtype=np.float64)
        
        # 计算每个进程数据的偏移量
        displacements = np.insert(np.cumsum(all_lengths), 0, 0)[:-1]
        
        # 接收所有数据
        print(f"Rank {rank}: Before comm.Gatherv")
        print(f"sendbuf: None")
        print(f"recvbuf[0]: all_data shape: {all_data.shape}")
        print(f"recvbuf[1]: all_lengths * 3: {all_lengths*3}")
        print(f"recvbuf[2]: displacements * 3: {displacements*3}")
        print(f"recvbuf[3]: MPI.DOUBLE")
        sys.stdout.flush()  # Ensure that output is immediately visible

        comm.Gatherv(sendbuf=None, recvbuf=[all_data, all_lengths*3, displacements*3, MPI.DOUBLE], root=storage_rank)

        print(f"Rank {rank}: After comm.Gatherv")
        sys.stdout.flush()        
        # 输出和验证
        print("Merged 3D coords in storage process:")
        print(all_data)
        print(f"Total number of 3D coords: {all_data.shape[0]}")
        sys.stdout.flush()
        assert all_data.shape[0] == np.sum(all_lengths)

if __name__ == '__main__':
    main()