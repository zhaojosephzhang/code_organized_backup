from mpi4py import MPI
import h5py
import numpy as np
import os
import sys

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Sample test HDF5 file (create only on rank 0)
test_file = "test_parallel_data.h5"
total_particles = 1000000

if rank == 0:
    if os.path.exists(test_file):
        os.remove(test_file)
    with h5py.File(test_file, "w") as f:
        f.create_dataset("PartType0/Coordinates", data=np.random.rand(total_particles, 3))
        f.create_dataset("PartType0/Masses", data=np.ones(total_particles))
comm.Barrier()  # Ensure file is created before others open it

# Each rank reads its chunk
chunk_size = total_particles // size
start = rank * chunk_size
end = (rank + 1) * chunk_size if rank < size - 1 else total_particles

with h5py.File(test_file, "r") as f:
    coords = f["PartType0/Coordinates"][start:end]
    masses = f["PartType0/Masses"][start:end]

print(f"Rank {rank} read coords shape: {coords.shape}, masses sum: {np.sum(masses)}")

# Gather all on rank 0
all_coords = comm.gather(coords, root=0)
all_masses = comm.gather(masses, root=0)

if rank == 0:
    coords_merged = np.vstack(all_coords)
    masses_merged = np.concatenate(all_masses)
    print("\nAfter gather:")
    print("Total coords:", coords_merged.shape)
    print("Total mass:", np.sum(masses_merged))
    assert coords_merged.shape == (total_particles, 3)
    assert np.sum(masses_merged) == total_particles
