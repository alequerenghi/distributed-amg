include("AMG.jl")

function main(; N = 1_000, N_AMG_iter = 20, ω = 1.0, θ = 0.2)
	MPI.Init()
	comm = MPI.COMM_WORLD
	myrank = MPI.Comm_rank(comm)
	root = 0

	# Build problem and AMG hierarchy
	A = Laplace_2D_5P(N)
	if root == myrank
		amg = setup_MPI(A, θ, ω, comm; interpolation_flag = 2)
	else
		amg = setup_MPI(comm)
	end

	println("$myrank: $(length(amg.levels)) levels")

	lvl = amg.levels[1]
	x, b, r = lvl.x, lvl.b, lvl.r
	layout = lvl.layout

	# Initial guess
	x .= 0

	# Build RHS on root and scatter
	println(size(A))
	bg = myrank == root ? A' * randn(size(A, 1)) : nothing
	counts = MPI.Gather(length(b), comm)
	sendbuf = myrank == root ? VBuffer(bg, counts) : VBuffer(nothing)
	MPI.Scatterv!(sendbuf, b, comm)
	b0 = copy(b)

	# Buffers for residual gathering
	rg = myrank == root ? Vector{Float64}(undef, sum(counts)) : nothing
	recvbuf = myrank == root ? VBuffer(rg, counts) : VBuffer(nothing)

	# Helper: compute and gather residual
	function compute_residual!()
		haloexchange!(x, lvl.x_ghosts, layout, 0, comm)
		CSR_mul_MPI!(r, lvl.A, x, lvl.x_ghosts, layout, comm)
		r .= b .- r
		MPI.Gatherv!(r, recvbuf, comm)
	end

	# Initial residual
	compute_residual!()
	if myrank == root
		r0 = norm(rg) / norm(b0)
		println("Initial residual: $r0")
	end

	# AMG iterations
	for k in 1:N_AMG_iter
		AMG_MPI!(amg, 1, comm; n_iter = 1)
		compute_residual!()

		if myrank == root
			println("Iter $k: residual = $(norm(rg))")
		end
	end

	# Final check
	if myrank == root
		rfinal = norm(rg)
		@assert rfinal < 1e-6 * r0 "AMG did not converge sufficiently"
		println("AMG test PASSED")
	end

	MPI.Finalize()
end

main()
