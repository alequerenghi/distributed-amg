using Serialization
include("../AMG.jl")

function main(matrixfilename::String; N = 1000, N_AMG_iter = 22, ω = 1.0, θ = 0.2, interpolation_flag = 2, n_smooth = 1)
	MPI.Init()

	comm = MPI.COMM_WORLD
	myrank = MPI.Comm_rank(comm)
	root = 0

	if root == myrank
        amg_glob = deserialize("amg_laplace2d9p_1000000")
        amg         = scatter_amg_MPI(amg_glob, comm)
        # if endswith(matrixfilename, ".bin")
        #     A = deserialize(matrixfilename)
        #     A = sparse(-A')
        # else
        #     A = Laplace_2D_9P(parse(Int, matrixfilename))
        # end
        # amg = setup_MPI(A, comm; θ, ω, interpolation_flag)
        # println(typeof(amg))
        amg_glob    = nothing
    else
        amg = scatter_amg_MPI(nothing, comm)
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
	lvl = amg.levels[1]
	CSR_mul_MPI!(lvl.b, randn(length(lvl.b)), lvl.layout, 1, comm)
	lvl.x .= 0

  iterations_MPI!(amg, n_smooth, comm)
	# b = @benchmark AMG_MPI!($amg, 1, $comm, n_iter=$n_smooth) evals=1 seconds=300 samples=100
	if root == myrank
		# show(stdout, "text/plain", b)
		println("\n")
	end
	# Should check results is correct. Also should reorder the vectors as in setup
  # iter = iterations_MPI!(amg, n_smooth, comm)
	MPI.Finalize()
end

function iterations_MPI!(amg::AMG_data_MPI{Tv, Ti}, n_smooth::Integer, comm::MPI.Comm, prec=1e-8) where {Tv, Ti}
    root = 0
	  b0 = copy(amg.levels[1].b)
    rb = sum(abs2, b0)
    rbg = MPI.Allreduce(rb, MPI.SUM, comm)
    cond = true
    iter = 0
    while cond
        AMG_MPI!(amg, 1, comm; n_iter = n_smooth)
        CSR_mul_MPI!(amg.levels[1].r, amg.levels[1].x, amg.levels[1].layout, 1, comm)
        r = sum(abs2, amg.levels[1].r - b0)
        rg = MPI.Allreduce(r, MPI.SUM, comm)
        cond = sqrt(rg)/sqrt(rbg) > prec
        iter += 1
        if root == MPI.Comm_rank(comm)
            println("Iter $iter residual: $(sqrt(rg)/sqrt(rbg))")
        end
	  end
	  return iter
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
