include("AMG.jl")
# test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
A = Laplace_2D_9P(3000)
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
x0 = rand(size(A, 1))
AMG_A.levels[1].b .= A' * x0
AMG_A.levels[1].x .= 0 # <= initial guess  1.this is the result that have to be returned

n_smooth = 1  # number of (pre and post) smoothing iterations
N_AMG_iter = 20 # number of AMG iterations
r0 = AMG_normalized_residuals(AMG_A)
t0 = time()
# AMG iterations
# NVTX.@range "Pinning" begin
#     ThreadPinning.pinthreads(0:7)
# end
x0_in = rand(size(A, 1))


function main()
    t1 = 0.0
    for iter in 1:22
        if iter == 2
            t1 = Base.time()
        end
        # iter = 0
        # continue_cond = true
        # xᵢ = copy(AMG_A.levels[1].x)
        # A = AMG_A.levels[1].A
        # x = AMG_A.levels[1].x
        # x .= x_in
        # b = AMG_A.levels[1].b
        # while continue_cond
        AMG!(AMG_A, 1, n_smooth)
    end
    t_end = Base.time() - t1
    println(t_end)
    # 		mul!(xᵢ, A', x)
    # 	xᵢ .-= b
    # 	val = norm(xᵢ)
    # 	println(val)
    # 	continue_cond = val > 1e-10
    # 	iter += 1
    # end
    # println(iter)
    # AMG_om!(AMG_A, 1, n_smooth, ω)

    # t1 = time()
    # r1 = AMG_normalized_residuals(AMG_A)
    # fct = (r1/r0) ^ (1/N_AMG_iter)
    # println(" ")
    # @printf("Time for %d AMG iterations (%.1e unknowns): %.2fs\n", N_AMG_iter, size(A, 1), t1-t0)
    # @printf("Final normalized residual: %.2e\n", r1)
    # @printf("Mean reduction factor: %.5f\n", fct)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
