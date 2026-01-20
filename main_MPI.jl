function main(; N = 100, N_AMG_iter = 22, ω = 1.0, θ = 0.2)
	MPI.Init()

	comm = MPI.COMM_WORLD

	A = Laplace_1D(N)
	amg = AMG_initialize_MPI(A, θ, ω, comm, interpolation_flag = 2)

	iterations_MPI(amg, comm, N_AMG_iter)

	MPI.Finalize()
end

function iterations_MPI(amg::AMG_data_MPI, comm::MPI.Comm, N_AMG_iter::Int64)

	for _ ∈ 1:N_AMG_iter
		AMG_MPI!(amg, 1, comm)
	end
	return amg
end
