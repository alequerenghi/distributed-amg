include("AMG.jl")

function main(; N = 2000, N_AMG_iter = 22, ω = 1.0, θ = 0.2, interpolation_flag = 2, n_smooth = 1)
	MPI.Init()

	comm = MPI.COMM_WORLD
	myrank = MPI.Comm_rank(comm)
	root = 0

	if root == myrank
		A = Laplace_2D_5P(N)
		amg = setup_MPI(A, comm; θ, ω, interpolation_flag)
	else
		amg = setup_MPI(nothing, comm)
	end
	lvl = amg.levels[1]
	CSR_mul_MPI!(lvl.b, randn(length(lvl.b)), lvl.layout, 1, comm)
	lvl.x .= 0

	b = @benchmark iterations_MPI!($amg, $n_smooth, $comm, $N_AMG_iter) evals=1 seconds=300 samples=100
	if root == myrank
		show(stdout, "text/plain", b)
		println("\n")
	end
	# Should check results is correct. Also should reorder the vectors as in setup
	MPI.Finalize()
end

function iterations_MPI!(amg::AMG_data_MPI{Tv, Ti}, n_smooth::Integer, comm::MPI.Comm, N_AMG_iter::Integer) where {Tv, Ti}
	# root = 0
	# myrank = MPI.Comm_rank(comm)
	# b0 = copy(amg.levels[1].b)
	for i ∈ 1:N_AMG_iter
		AMG_MPI!(amg, 1, comm; n_iter = n_smooth)
		# CSR_mul_MPI!(amg.levels[1].r, amg.levels[1].x, amg.levels[1].layout, 1, comm)
		# r = norm(amg.levels[1].r - b0)^2
		# rb = norm(b0)^2
		# rg = MPI.Reduce(r, MPI.SUM, comm)
		# rbg = MPI.Reduce(rb, MPI.SUM, comm)
		# if root == myrank
		# 	println("Iter $i: $(sqrt(rg)/sqrt(rbg))")
		# end
	end
	return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
	main(N = parse(Int, ARGS[1]))
end