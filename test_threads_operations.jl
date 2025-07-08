include("include.jl")
@include("Utilities")
@include("AMG")

# test matrix = -∇² on 1000x1000 2D grid
# A = Laplace_2D_9P(1000)

# To use RBF-FD discretization of -∇²
# minus sign because A must be positive definite, transpose because it must be stored by rows
A = sparse(-∇²')

# strong connections threshold
θ = 0.2

# over relaxation factor for Gauss-Seidel smoothing
ω = 1.35

# Setup AMG
# interpolation_flag:
# 1 : direct interpolation
# 2 : standard interpolation
AMG_A = AMG_initialize(A, θ, ω, interpolation_flag=2)

vfinished = zeros(Bool, n_threads)

n_threads = 8 # to be set by hand from 1 to the max number of threads to measure speedup
idle_work = 500 # for sync_threads!()

t0 = time()
@threads for thread = 1 : n_threads
    #smooth_threads!(AMG_A, 1, 500, thread, n_threads)
    for it = 1 : 500
        #residuals_threads!(AMG_A.levels[1].r, AMG_A.levels[1].b, A, AMG_A.levels[1].x, thread, n_threads)
        #CSR_mul_threads!(AMG_A.levels[2].b, AMG_A.levels[1].Pᵀ, AMG_A.levels[1].r, thread, n_threads)
        correction_threads!(AMG_A.levels[1].x, AMG_A.levels[1].P, AMG_A.levels[2].x, thread, n_threads)
        #sync_threads!(thread, n_threads, vfinished, idle_work)
    end
end
t1 = time()

display(t1-t0)
