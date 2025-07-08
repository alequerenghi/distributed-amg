include("../../AMG.jl")
using ThreadPinning, NVTX
# test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
A = Laplace_2D_9P(1000)
# To use RBF-FD discretization of -∇²
# minus sign because A must be positive definite, transpose because it must be stored by rows
#A = sparse(-∇²')

# strong connections threshold
θ = 0.2

# over relaxation factor for Gauss-Seidel smoothing
ω = 1.0 #1.35

# Setup AMG
# interpolation_flag:
# 1 : direct interpolation
# 2 : standard interpolation

AMG_A = AMG_initialize(A, θ, ω, interpolation_flag=2, n_levels=5)
display(AMG_A)
AMG_A_GPU = convert_amg_data_to_gpu(AMG_A)
display(AMG_A_GPU)