include("AMG.jl")


function main(; N_points=100, N_AMG_iter=22, ω=1.0, θ=0.2)
    # test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
    A = Laplace_2D_9P(N_points)
    # A = sparseMatrixForAMG
    # To use RBF-FD discretization of -∇²
    # minus sign because A must be positive definite, transpose because it must be stored by rows
    #A = sparse(-∇²')

    # strong connections threshold
    # θ = 0.2

    # over relaxation factor for Gauss-Seidel smoothing
    # ω = 1.0 #1.35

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
    iterations(AMG_A, n_smooth, N_AMG_iter)
end

function iterations(amg::AMG_data{Tv,Ti}, n_smooth, N_AMG_iter) where {Tv,Ti}
    for _ in 1:N_AMG_iter
        AMG!(amg, 1, n_smooth)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
