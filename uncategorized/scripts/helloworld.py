from mpi4py import MPI
import sys
import socket

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    hostname = socket.gethostname()
    
    print(f"Hello World from process {rank} of {size} on {hostname}")
    sys.stdout.flush()

if __name__ == "__main__": 
    main()
