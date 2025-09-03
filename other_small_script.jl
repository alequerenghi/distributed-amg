using Distributed
using MPI
using MPIClusterManagers

# Start MPI cluster
manager = MPIManager(np = 4)

# Only run this on the main process (rank 0)
# Initialize MPI (required)


# Spawn workers (MPI ranks) via MPIClusterManagers
addprocs(manager)

@everywhere using MPI

# Broadcast variables or functions to all ranks
@everywhere function hello_from_worker()
	println("Hello from rank $(MPI.Comm_rank(MPI.COMM_WORLD))")
end

# Run function on all MPI workers
@mpi_do manager hello_from_worker()