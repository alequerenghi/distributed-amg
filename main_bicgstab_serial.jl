include("AMG.jl")

# test matrix = -∇² on 1000x1000 2D grid
A = Laplace_2D_9P(1000)

# To use RBF-FD discretization of -∇²
# minus sign because A must be positive definite, transpose because it must be stored by rows
#A = sparse(-∇²')

# strong connections threshold
θ = 0.2

# over relaxation factor for Gauss-Seidel smoothing
ω = 1.0

# Setup AMG
# interpolation_flag:
# 1 : direct interpolation
# 2 : standard interpolation
AMG_A = AMG_initialize(A, θ, ω, interpolation_flag=2)

# Example of RHS filled with 1:  b = [1 1 ... 1 1]ᵀ
b = A'*ones(size(A,1))
b0 = copy(b)

n_smooth_AMG    = 1  # number of (pre and post) smoothing iterations
n_iter_BiCGStab = 10 # number of BiCGStab iterations

x, time_bicgstab_AMG = bicgstab_AMG!(AMG_A, b, n_iter_BiCGStab, n_smooth_AMG)
r1 = norm(A'*x - b0) / norm(b0)

println(" ")
@printf("Time for %d BiCGStab/AMG iterations (%.1e unknowns): %.2fs\n", n_iter_BiCGStab, size(A,1), time_bicgstab_AMG)
@printf("Final normalized residual: %.2e\n", r1)
