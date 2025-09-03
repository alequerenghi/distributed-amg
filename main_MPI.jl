using MPI

include("AMG.jl")

function main(; N_points=2000, N_AMG_iter=22)
    MPI.Init()

    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    root = 0

    if rank == root
        AMG_A = init(N_points)
    else
        AMG_A = nothing
    end

    AMG_A = MPI.bcast(AMG_A, root, comm)

    iterations!(AMG_A, comm, N_AMG_iter)

    MPI.Finalize()
    # if rank == root
    #     mul!(AMG_A.levels[1].r, AMG_A.levels[1].A, AMG_A.levels[1].x)
    #     @show norm(AMG_A.levels[1].r .- AMG_A.levels[1].b)
    # end
end

function init(N_points)
    # test matrix = -∇² on 1000x1000 2D grid
    A = Laplace_2D_9P(N_points)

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
    AMG_A.levels[1].b .= A' * ones(size(A, 1))
    AMG_A.levels[1].x .= 0 # <= initial guess
    AMG_A
end

function iterations!(AMG_A::AMG_data{Tv,Ti}, comm::MPI.Comm, N_AMG_iter) where {Tv,Ti}
    t1 = 0.0
    for iter ∈ 1:N_AMG_iter
        if iter == 2
	    t1 = Base.time()
        end
        AMG_MPI!(AMG_A, 1, comm)
    end
    t_end = Base.time() - t1
    println(t_end)
end


main()
