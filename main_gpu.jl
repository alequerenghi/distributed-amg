include("AMG.jl")
using ThreadPinning, NVTX
# test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
A = Laplace_2D_9P(2000)
# A = sparseMatrixForAMG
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
# Random solution
x0 = rand(size(A,1))
AMG_A.levels[1].b .= A'*x0
AMG_A.levels[1].x .= 0 # <= initial guess

n_smooth   = 1  # number of (pre and post) smoothing iterations
N_AMG_iter = 20 # number of AMG iterations
r0 = AMG_normalized_residuals(AMG_A)
AMG_A_GPU = convert_amg_data_to_gpu!(AMG_A)

#mutable struct???
temp = AMG_A.levels[1].b #
temp .= A'*x0
temp_gpu = convert_to_cuarray!(temp)
AMG_A_GPU.levels[1].b = temp_gpu

t0 = time()
# AMG iterations
# NVTX.@range "Pinning" begin
#     ThreadPinning.pinthreads(0:7)
# end
function main_gpu()
    for AMG_iter = 1 : N_AMG_iter
        AMG_GPU!(AMG_A_GPU, 1, n_smooth)
    end
end
#AMG_om!(AMG_A, 1, n_smooth, ω)

main_gpu()
t1 = time()
r1 = AMG_normalized_residuals(AMG_A)
fct  = (r1/r0) ^ (1/N_AMG_iter)
println(" ")
@printf("Time for %d AMG iterations (%.1e unknowns): %.2fs\n", N_AMG_iter, size(A,1), t1-t0)
@printf("Final normalized residual: %.2e\n", r1)
@printf("Mean reduction factor: %.5f\n", fct)

