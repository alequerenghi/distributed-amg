include("AMG.jl")

function main(N)
	MPI.Init()
	HYPRE.Init()
	comm = MPI.COMM_WORLD
	myid = MPI.Comm_rank(comm)
	num_procs = MPI.Comm_size(comm)

	# 2D Grid dimensions: N x N
	total_rows = N * N

	# 1D row-based domain decomposition
	local_rows = div(total_rows, num_procs)
	ilower = myid * local_rows + 1
	iupper = (myid == num_procs - 1) ? total_rows : ilower + local_rows - 1

	# 1. Initialize Distributed Matrix and Vectors
	A = HYPREMatrix(comm, ilower, iupper)
	b = HYPREVector(comm, ilower, iupper)

	A_assembler = HYPRE.start_assemble!(A)
	b_assembler = HYPRE.start_assemble!(b)

	# 2. Assemble the 5-Point Stencil
	for i in ilower:iupper
		idx = i - 1
		grid_y = div(idx, N)
		grid_x = idx % N

		cols = Int[]
		vals = Float64[]

		# Center diagonal
		push!(cols, i)
		push!(vals, 4.0)

		# Left neighbor
		if grid_x > 0
			push!(cols, i - 1)
			push!(vals, -1.0)
		end

		# Right neighbor
		if grid_x < N - 1
			push!(cols, i + 1)
			push!(vals, -1.0)
		end

		# Bottom neighbor
		if grid_y > 0
			push!(cols, i - N)
			push!(vals, -1.0)
		end

		# Top neighbor
		if grid_y < N - 1
			push!(cols, i + N)
			push!(vals, -1.0)
		end

		# HYPRE.jl expects a 1xM matrix for values
		HYPRE.assemble!(A_assembler, [i], cols, reshape(vals, 1, length(vals)))

		# Right-hand side (forcing function f = 1.0)
		HYPRE.assemble!(b_assembler, [i], [1.0])
	end

	HYPRE.finish_assemble!(A_assembler)
	HYPRE.finish_assemble!(b_assembler)

	# 3. Configure BoomerAMG
	solver = HYPRE.BoomerAMG(;
		PrintLevel = 0,        # Print summary of the solve
		MaxIter = 22,         # Maximum V-cycles
		Tol = 0.0,            # Convergence tolerance
		CoarsenType = 10,      # HMIS coarsening (highly efficient for 2D/3D Poisson)
		RelaxType = 6,         # Symmetric Gauss-Seidel smoother
		NumSweeps = 1,          # Sweeps per level
	)

	# 4. Solve the system
	# HYPRE.solve automatically creates and manages the solution vector 'x'
	x = zero(b)
	t0 = MPI.Wtime()
	HYPRE.HYPRE_BoomerAMGSetup(solver, A, b, x)
	t1 = MPI.Wtime()
	println("Setup time: $(t1-t0)s")
	b = @benchmark HYPRE.HYPRE_BoomerAMGSolve($solver, $A, $b, $x) samples=100 evals=1 seconds=300

	if myid == 0
		show(IOContext(stdout, :color => true), "text/plain", b)
		println("\n")
	end

end

if abspath(PROGRAM_FILE) == @__FILE__
	main(parse(Int, ARGS[1]))
end
