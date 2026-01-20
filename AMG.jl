using Distributed

@everywhere using SparseArrays, SuiteSparse, LinearAlgebra, Printf, Base.Threads, MPI, MPIPreferences

include("src/ijv_post.jl")
include("src/queue.jl")
include("src/pre.jl")
include("src/CF_splitting.jl")
include("src/direct_interpolation.jl")
include("src/standard_interpolation.jl")

include("src/parallel.jl")
include("src/sync_threads.jl")
include("src/levels.jl")
include("src/SMv.jl")
include("src/SMv_threads.jl")
include("src/SMV_distributed.jl")
include("src/SMV_MPI.jl")
include("src/bicgstab.jl")
include("src/poisson_2D_matrices.jl")
include("src/1D_matrices.jl")
include("src/utilities.jl")
include("src/kernel/kernel_spmv.jl")



