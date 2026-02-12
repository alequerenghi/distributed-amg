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
		amg = setup_MPI(A, θ, ω, comm; interpolation_flag = 2)
	else
		amg = setup_MPI(comm)
	end

	bmpi = @benchmark iterations_MPI($amg, $comm, $N_AMG_iter) samples = 100 seconds = 100 evals = 1 teardown = (MPI.Barrier($comm))

	if 0 == comm_rank
		println("\n\nMPI version")
		show(stdout, MIME("text/plain"), bmpi)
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


main(N_points = parse(Int, ARGS[1]))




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