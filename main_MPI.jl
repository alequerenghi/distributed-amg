using Distributed, MPIClusterManagers, MPI
MPI.Init()
manager = MPIClusterManagers.start_main_loop()

addprocs(MPIWorkerManager())

@everywhere using MPI
include("AMG.jl")
#using ..My_Barrier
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
AMG_A = AMG_initialize(A, θ, ω, interpolation_flag = 2)

# Example of RHS filled with 1:  b = [1 1 ... 1 1]ᵀ
x0 = rand(size(A, 1))
AMG_A.levels[1].b .= A'*ones(size(A, 1))
AMG_A.levels[1].x .= 0 # <= initial guess

n_smooth   = 1
N_AMG_iter = 20
#r0 = AMG_normalized_residuals(AMG_A)

# n_threads = nworkers() # n_threads = 1 to measure speedup

x_in = copy(x0)
@everywhere AMG = $AMG_A
iter = 0
comtinueCondition = true
xᵢ = copy(AMG_A.levels[1].x)
A = AMG_A.levels[1].A
x = AMG_A.levels[1].x
x .= x_in
b = AMG_A.levels[1].b
while comtinueCondition
	println("here")
	AMG_MPI!(AMG_A, 1, n_smooth, MPIWorkerManager())
	mul!(xᵢ, A', x)
	xᵢ .-= b
	global comtinueCondition = norm(xᵢ) > 1e-10
	global iter += 1
end
println(iter)
MPI.Barrier(MPI.COMM_WORLD)
MPI.Finalize()
MPIClusterManagers.stop_main_loop(manager)

# t1 = time()
# r1 = AMG_normalized_residuals(AMG_A)
# fct = r1 ^ (1/N_AMG_iter)

# println(" ")
# @printf("Time for %d AMG iterations (%.1e unknowns): %.2fs\n", N_AMG_iter, size(A, 1), t1-t0)
# @printf("Final normalized residual: %.2e\n", r1)
# @printf("Mean reduction factor: %.3f\n", fct)
