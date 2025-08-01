using MPI


@everywhere function smooth_MPI!()

	x = AMG.levels[l].x
	b = AMG.levels[l].b
	M = AMG.levels[l].M
	Md = AMG.levels[l].Md
	y = AMG.levels[l].xJacobi
	comm = MPI.COMM_WORLD
	comm_size = MPI.Comm_size(comm)
	rank = MPI.Comm_rank(comm)
	@show rank
	root = 0

	@inbounds @fastmath for _ ∈ 1:n_iter
		N = length(x)
		counts = split_count(N, comm_size)
		if rank == 0
			send_vbuff = VBuffer(x, counts)
		else
			send_vbuff = VBuffer(nothing)
		end
		local_n = counts[rank+1]
		local_x = Vector{eltype(x)}(undef, local_n)
		MPI.Scatterv!(send_vbuff, local_x, root, comm)
		stop = sum(counts[1:(rank+1)])
		start = stop - local_n + 1
		CSR_mul_MPI!(y, M, x, start, stop)
		MPI.Reduce!(y, MPI.SUM, root, comm)
		if rank == 0
			println("ciao")
			y .+= Md .* b
			x .= y
		end
	end
	return nothing
end

@everywhere function CSR_mul_MPI!(y, A, x, start, stop)
	for i in 1:A.m
		s = 0.0
		for k in nzrange(A, i)
			j = A.rowval[k]
			if j < start
				continue
			elseif j > stop
				break
			end
			v = A.nzval[k]
			s += v * x[j-start+1]
		end
		y[i] = s
	end
end
