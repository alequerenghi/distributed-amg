function main(; N_points = 100, N_AMG_iter = 22, ω = 1.0, θ = 0.2)
	MPI.Init()

	comm = MPI.COMM_WORLD
	comm_rank = MPI.Comm_rank(comm)
	root = 0

	if root == comm_rank
		A = Laplace_2D_9P(N_points)
		amg = AMG_initialize(A, θ, ω, interpolation_flag = 2)
		amg.levels[1].b .= A' * ones(size(A, 1))
		amg.levels[1].x .= 0
	else
		amg = nothing
	end

	iterations_MPI(amg, comm, N_AMG_iter)

	MPI.Finalize()
end

function iterations_MPI(amg::Union{AMG_data, Nothing}, comm::MPI.Comm, N_AMG_iter::Int64)
	comm_rank = MPI.Comm_rank(comm)
	root = 0

	if root == comm_rank
		A₀ = amg.A₀
	else
		A₀ = nothing
	end

	levels = scatter_levels(amg, comm)
	if root == comm_rank
		levels[1].x .= amg.levels[1].x
		levels[1].b .= amg.levels[1].b
		for l in 1:length(levels)
			levels[l].Md .= amg.levels[l].Md
		end
	end

	for _ ∈ 1:N_AMG_iter
		AMG_MPI!(levels, A₀, 1, comm)
	end
	return levels
end
