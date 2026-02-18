include("AMG.jl")
include("main_serial.jl")
include("main_MPI.jl")

function main(; N_points = 100, N_AMG_iter = 22, ω = 1.0, θ = 0.2, n_smooth = 1)
	MPI.Init()

	comm      = MPI.COMM_WORLD
	comm_rank = MPI.Comm_rank(comm)
	root      = 0

	if comm_rank == root
		A   = Laplace_1D(N_points)
		amg = AMG_initialize(A, θ, ω; interpolation_flag = 2)

		amg.levels[1].b .= A' * ones(size(A, 1))
		amg.levels[1].x .= 0
		bserial = @benchmark iterations($amg, $n_smooth, $N_AMG_iter) samples = 100 seconds = 100 evals = 1
		println("\nSerial version")
		show(stdout, MIME("text/plain"), bserial)
		println('\n')
		amg = setup_MPI(A, comm; θ, ω, interpolation_flag = 2)
	else
		amg = setup_MPI(nothing, comm)
	end
	lvl = amg.levels[1]
	CSR_mul_MPI!(lvl.b, randn(length(lvl.b)), lvl.layout, 1, comm)
	lvl.x .= 0

	bmpi = @benchmark iterations_MPI!($amg, $n_smooth, $comm, $N_AMG_iter) samples = 100 seconds = 100 evals = 1 teardown = (MPI.Barrier($comm))

	if 0 == comm_rank
		println("\n\nMPI version")
		show(stdout, MIME("text/plain"), bmpi)
		println("\n")
	end

	MPI.Barrier(comm)
	MPI.Finalize()
end

# function benchmark_mpi(f, comm; reps = 10)
# 	comm_rank = MPI.Comm_rank(comm)
# 	times = Float64[]
# 	for _ ∈ 1:reps
# 		MPI.Barrier(comm)
# 		t0 = Base.time()
# 		f()
# 		tot_time = Base.time() - t0
# 		push!(times, tot_time)
# 	end
# 	if 0 == comm_rank
# 		println("Benchmark Trial: $reps samples.")
# 		println("Mean: $(mean(times))ms ± $(std(times))ms")
# 	end
# 	return nothing
# end


main(N_points = parse(Int, ARGS[1]))