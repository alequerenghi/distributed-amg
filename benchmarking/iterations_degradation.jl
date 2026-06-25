using Random
using Serialization
include("../AMG.jl")

function main(matrixfile::String; N_AMG_iter = 22, ω = 1.0, θ = 0.2, interpolation_flag = 2, n_smooth = 1)
    MPI.Init()

    comm = MPI.COMM_WORLD
    myrank = MPI.Comm_rank(comm)
    root = 0

    Random.seed!(42 + myrank)
    r, q = divrem(100, MPI.Comm_size(comm))
    iterations_required_serial = Vector{Int}(undef, q > myrank ? r + 1 : r)

    if endswith(matrixfile, ".bin")
        A = deserialize(matrixfile) # Laplace_2D_5P(N) # 
        A = sparse(-A')
    else
        A = Laplace_2D_9P(parse(Int, matrixfile))
    end

    amg = AMG_initialize(A, θ, ω)
    for iter ∈ 1:length(iterations_required_serial)
        amg.levels[1].b .= A' * randn(A.m)
        amg.levels[1].x .= 0

        iterations_required_serial[iter] = iterations_serial!(amg, 1)
    end

    N = size(A, 1)

    if 0 == myrank
        iterations_required_serial_global = zeros(Int, 100)
        sizes = [q > mpirank ? r + 1 : r for mpirank in 0:(MPI.Comm_size(comm)-1)]
        counts = VBuffer(iterations_required_serial_global, sizes)
        MPI.Gatherv!(iterations_required_serial, counts, comm)
        iterations_required_mpi_global    = zeros(Int, 100)
        sizs_cumulative = cumsum(sizes)
        current_mpirank = 1
    else
        MPI.Gatherv!(iterations_required_serial, nothing, comm)
    end
    amg = nothing
    GC.gc()

    if root == myrank
        amg, perm = setup_MPI(A, comm; θ, ω, interpolation_flag)
        b_g = Vector{Float64}(undef, A.m)
    else
        A = nothing
        amg = setup_MPI(nothing, comm)
    end
    # for i ∈ 0:MPI.Comm_size(comm)
    #     if MPI.Comm_rank(comm) == i
    #         println("Size of amg: $(round(Base.summarysize(amg) / 2^30, sigdigits=4)) GB on rank $(MPI.Comm_rank(comm))")
    #     end
    #     MPI.Barrier(comm)
    # end
    # amg_size = MPI.Reduce(Base.summarysize(amg.levels), MPI.SUM, comm)
    # amg_nnz = MPI.Reduce(sum([Base.summarysize(amg.levels[i].layout.Mₗ) for i ∈ 1:amg.n_levels]), MPI.SUM, comm)
    # if root == myrank
    #     println("Cumulative size: $(round(amg_size / 2^30, sigdigits=4)) GB")
    #     println("Size of M: $(round(amg_nnz / 2^20, sigdigits=4))")
    # end
    for iter ∈ 1:100
        if 0 == myrank
            sizs_cumulative[current_mpirank] < iter ? current_mpirank+=1 : current_mpirank;
            Random.seed!(42 + current_mpirank - 1)
            CSR_mul!(b_g, A, randn(A.m))
            inject_solution!(amg, b_g, comm)
        else
            inject_solution!(amg, nothing, comm)
        end

        amg.levels[1].x .= 0

        if 0 == myrank
						iterations_required_mpi_global[iter] = iterations_MPI!(amg, n_smooth, comm)
				else
						iterations_MPI!(amg, n_smooth, comm)
				end
    end

    if myrank == 0
        println("\n=========================================")
        println("--- Iteration test results            ---")
        println("=========================================")
        @printf("MPI Ranks         : %d\n", MPI.Comm_size(comm))
        @printf("Matrix Dimension  : %d x %d\n", N, N)
        @printf("MPI executions    : %d, Min: %d, Max: %d\n",
                median(iterations_required_mpi_global),
                minimum(iterations_required_mpi_global),
                maximum(iterations_required_mpi_global))
        @printf("Serial executions : %d, Min: %d, Max: %d\n",
                median(iterations_required_serial_global),
                minimum(iterations_required_serial_global),
                maximum(iterations_required_serial_global))
        println("-----------------------------------------")
    end
    MPI.Finalize()
end

function iterations_MPI!(amg::AMG_data_MPI{Tv, Ti}, n_smooth::Integer, comm::MPI.Comm; prec=1e-8, max_iter=500) where {Tv, Ti}
    root = 0
	  b0 = copy(amg.levels[1].b)
    rb = sum(abs2, b0)
    rbg = MPI.Allreduce(rb, MPI.SUM, comm)
    cond = true
    iter = 0
    while cond && max_iter > iter
        AMG_MPI!(amg, 1, comm; n_iter = n_smooth)
        CSR_mul_MPI!(amg.levels[1].r, amg.levels[1].x, amg.levels[1].layout, 1, comm)
        r = sum(abs2, amg.levels[1].r - b0)
        rg = MPI.Allreduce(r, MPI.SUM, comm)
        cond = sqrt(rg)/sqrt(rbg) > prec
        iter += 1
	  end
	  return iter
end

function iterations_serial!(amg::AMG_data{Tv, Ti}, n_smooth::Integer, prec=1e-8) where {Tv, Ti}
    b0 = copy(amg.levels[1].b)
    CSR_mul!(amg.levels[1].r, amg.levels[1].A, amg.levels[1].x)
    nb0 = norm(b0)
    r0 = norm(amg.levels[1].r .- b0) / nb0
    iter = 0
    while r0 > prec
        AMG!(amg, 1, n_smooth)
        CSR_mul!(amg.levels[1].r, amg.levels[1].A, amg.levels[1].x)
        r0 = norm(amg.levels[1].r .- b0)  / nb0
        iter += 1
    end
    return iter
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
