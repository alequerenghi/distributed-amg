using MPI

include("AMG.jl")

function main(; N_points=1000, N_AMG_iter=22)
    MPI.Init()

    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    root = 0

    if rank == root
        AMG_A = init(N_points)
    else
        AMG_A = nothing
    end

    iterations!(AMG_A, comm, N_AMG_iter)

    MPI.Finalize()
    # if rank == root
    #     mul!(AMG_A.levels[1].r, AMG_A.levels[1].A, AMG_A.levels[1].x)
    #     @show norm(AMG_A.levels[1].r .- AMG_A.levels[1].b)
    # end
end

function init(N_points)::AMG_data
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

function iterations!(AMG_A, comm::MPI.Comm, N_AMG_iter)
    comm_rank = MPI.Comm_rank(comm)
    root = 0
    comm_size = MPI.Comm_size(comm)

    t1 = Base.time()
    for _ ∈ 1:N_AMG_iter
        AMG_MPI!(AMG_A, 1, comm)
    end
    t_end = Base.time() - t1

    t_end = MPI.Reduce([t_end], MPI.SUM, comm)
    if comm_rank == root
        println(t_end[1] / comm_size)
    end
end


main()
