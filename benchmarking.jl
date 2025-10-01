using MPI, BenchmarkTools, SparseArrays

include("AMG.jl")

function main(; N_points = 1000, N_AMG_iter = 22, ω = 1.0, θ = 0.2, n_smooth = 1)
	MPI.Init()

	comm      = MPI.COMM_WORLD
	comm_rank = MPI.Comm_rank(comm)
	root      = 0

	if comm_rank == root
		A = Laplace_2D_9P(N_points)
		amg = AMG_initialize(A, θ, ω; interpolation_flag = 2)
		amg.levels[1].b .= A' * ones(size(A, 1))
		amg.levels[1].x .= 0
		levels = amg.levels
	else
		amg = nothing
		levels = Vector{AMG_level{Float64, Int64}}(undef, 0)
	end

	# benchmark_mpi(() -> scatter_levels!(levels, 1.0, comm), comm; reps = 30)
	slevels = @benchmark scatter_levels!($levels, 1.0, $comm) samples = 30 seconds = 100 evals = 1 teardown = (MPI.Barrier($comm))
	# MPI.Barrier(comm)
	# sall = @benchmark scatter_all($amg, $comm) samples = 10 seconds = 100 evals = 1 teardown = (MPI.Barrier($comm))
	# MPI.Barrier(comm)

	if 0 == comm_rank
		# show(stdout, MIME("text/plain"), slevels)
		# println("\n")
		# show(stdout, MIME("text/plain"), sall)
		# println('\n')
	end

	MPI.Barrier(comm)
	MPI.Finalize()
end

function benchmark_mpi(f, comm; reps = 10)
	comm_rank = MPI.Comm_rank(comm)
	times = Float64[]
	for _ ∈ 1:reps
		MPI.Barrier(comm)
		t0 = Base.time()
		f()
		tot_time = Base.time() - t0
		push!(times, tot_time)
	end
	if 0 == comm_rank
		println("Benchmark Trial: $reps samples.")
		println("Mean: $(mean(times))ms ± $(std(times))ms")
	end
	return nothing
end

struct AMG_level_MPI{Tv, Ti}
	A::SparseMatrixCSC{Tv, Ti}
	P::SparseMatrixCSC{Tv, Ti}
	Pᵀ::SparseMatrixCSC{Tv, Ti}
	M::SparseMatrixCSC{Tv, Ti}
	x::Vector{Tv}
	b::Vector{Tv}
	r::Vector{Tv}
	xJacobi::Vector{Tv}
	function AMG_level_MPI{Tv, Ti}(A::SparseMatrixCSC{Tv, Ti}, P::SparseMatrixCSC{Tv, Ti}, M::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
		n = size(A, 2)
		x = Vector{Tv}(undef, n)
		b = Vector{Tv}(undef, n)
		r = Vector{Tv}(undef, n)
		xJacobi = Vector{Tv}(undef, n)
		return new(A, P, P', M, x, b, r, xJacobi)
	end
end
AMG_level_MPI(A::SparseMatrixCSC{Tv, Ti}, P::SparseMatrixCSC{Tv, Ti}, M::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti} = AMG_level_MPI{Tv, Ti}(A, P, M)

get_params(A::AMG_data{Tv, Ti}) where {Tv, Ti} = (Tv, Ti)

function scatter_all(amg::Union{AMG_data, Nothing}, comm::MPI.Comm)
	comm_rank = MPI.Comm_rank(comm)
	root = 0

	if root == comm_rank
		dtypes   = get_params(amg)
		n_levels = length(amg.levels)
	else
		dtypes   = ()
		n_levels = 0
	end
	Tv, Ti   = MPI.bcast(dtypes, comm)
	n_levels = MPI.Bcast(n_levels, root, comm)
	levels   = Vector{AMG_level_MPI{Tv, Ti}}(undef, 0)

	for l ∈ 1:n_levels
		if root == comm_rank
			A = amg.levels[l].A
			M = amg.levels[l].M
			P = amg.levels[l].P
		else
			A = nothing
			M = nothing
			P = nothing
		end
		A = broadcast_spm(A, comm, Tv, Ti)
		M = broadcast_spm(M, comm, Tv, Ti)
		P = broadcast_spm(P, comm, Tv, Ti)
		push!(levels, AMG_level_MPI(A, P, M))
	end
	return levels
end


# function gather(x::Vector{Float64}, comm::MPI.Comm)::Vector{Float64}
#     comm_rank = MPI.Comm_rank(comm)
#     comm_size = MPI.Comm_size(comm)
#     range_rank = myrange(length(x), comm_size, comm_rank + 1)
#     N = length(range_rank)
#     local_y = Vector{Float64}(undef, N)
#     x_pad = [0.0; x; 0.0]
#     MPI.Bcast!(x_pad, comm)
#     for (i, i_range) in enumerate(range_rank)
#         local_y[i] = (x_pad[i_range] + x_pad[i_range+2]) / 2
#     end

#     y = similar(x)
#     if comm_rank == 0
#         counts = compute_column_chunk(length(y), comm_size)
#         output_sendbuf = VBuffer(y, counts)
#     else
#         output_sendbuf = VBuffer(nothing)
#     end
#     MPI.Gatherv!(local_y, output_sendbuf, comm)
#     return y
# end

# function halo(x::Vector{Float64}, comm::MPI.Comm)::Vector{Float64}
#     comm_rank = MPI.Comm_rank(comm)
#     comm_size = MPI.Comm_size(comm)
#     counts = compute_column_chunk(length(x), comm_size)
#     N = counts[comm_rank+1]
#     local_y = Vector{Float64}(undef, N)
#     if comm_rank == 0
#         x_sendbuff = VBuffer(x, counts)
#     else
#         x_sendbuff = VBuffer(nothing)
#     end

#     local_x = Vector{Float64}(undef, N)
#     MPI.Scatterv!(x_sendbuff, local_x, comm)

#     next = mod(comm_rank + 1, comm_size)
#     prev = mod(comm_rank - 1, comm_size)

#     left_ghost = Ref{Float64}(0.0)
#     right_ghost = Ref{Float64}(0.0)

#     reqs = MPI.MultiRequest(4)

#     MPI.Isend(Ref{Float64}(local_x[1]), comm, reqs[1]; dest=prev)
#     MPI.Isend(Ref{Float64}(local_x[end]), comm, reqs[2]; dest=next)
#     MPI.Irecv!(right_ghost, comm, reqs[3]; source=next)
#     MPI.Irecv!(left_ghost, comm, reqs[4]; source=prev)

#     MPI.Waitall(reqs)

#     if comm_rank == 0
#         local_x = [0.0; local_x; right_ghost[]]
#     elseif comm_rank == comm_size - 1
#         local_x = [left_ghost[]; local_x; 0.0]
#     else
#         local_x = [left_ghost[]; local_x; right_ghost[]]
#     end

#     for i ∈ 1:N
#         local_y[i] = (local_x[i] + local_x[i+2]) / 2
#     end

#     y = similar(x)
#     if comm_rank == 0
#         output_sendbuf = VBuffer(y, counts)
#     else
#         output_sendbuf = VBuffer(nothing)
#     end
#     MPI.Gatherv!(local_y, output_sendbuf, comm)
#     return y
# end



main()
