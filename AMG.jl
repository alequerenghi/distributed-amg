using SparseArrays, SuiteSparse, LinearAlgebra, Printf, CUDA, NVTX

include("src/ijv_post.jl")
include("src/queue.jl")
include("src/pre.jl")
include("src/CF_splitting.jl")
include("src/direct_interpolation.jl")
include("src/standard_interpolation.jl")

include("src/converters/convert.jl")
include("src/parallel.jl")
include("src/sync_threads.jl")
include("src/SMv.jl")
include("src/SMv_threads.jl")
include("src/levels.jl")
include("src/bicgstab.jl")
include("src/poisson_2D_matrices.jl")
include("src/utilities.jl")
include("src/kernel/kernel_spmv.jl")
include("src/utility_GPU.jl")



