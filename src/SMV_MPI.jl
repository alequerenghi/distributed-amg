function smooth_MPI!(level::Vector{AMG_level_MPI{Tv, Ti}}, n_iter::Int, comm::MPI.Comm) where {Tv, Ti}
	A = level.A
	b=level.b
	x=level.x_local
	ghosts=level.x_ghosts
	interior=level.interior
	interface=level.interface
	sendmap=level.sendmap
	recvmap=level.recvmap
	layout=level.layout

	sendbuf = Dict{Ti, Vector{Tv}}()
	recvbuf = Dict{Ti, Vector{Tv}}()

	for (k, v) ∈ sendmap
		sendbuf[k] = Vector{Tv}(undef, length(v))
	end

	for (k, v) ∈ recvmap
		recvbuf[k] = Vector{Tv}(undef, length(v))
	end

	myrank = MPI.Comm_rank(comm)

	for _ ∈ 1:n_iter

		haloexchange!(x, ghosts, sendmap, recvmap, sendbuf, recvbuf, comm)

		for i in interior
			diag = zero(Tv)
			s    = zero(Tv)
			for k ∈ nzrange(A, i)
				j  = A.rowval[k]
				nz = A.nzval[k]
				if i == layout.globaltolocal[j]
					diag = nz
				elseif layout.owner[j] == myrank
					s += nz * x[layout.globaltolocal[j]]
				else
					s += nz * ghosts[layout.ghosttolocal[j]]
				end
			end
			x[i] = (b[i] - s)/diag
		end

		haloexchange!(x, ghosts, sendmap, recvmap, sendbuf, recvbuf, comm)

		for i ∈ interface
			diag = zero(Tv)
			s    = zero(Tv)
			for k in nzrange(A, i)
				j  = A.rowval[k]
				nz = A.nzval[k]
				if i == layout.globaltolocal[j]
					diag = nz
				elseif layout.owner[j] == myrank
					s += nz * x[layout.globaltolocal[j]]
				else
					s += nz * ghosts[layout.ghosttolocal[j]]
				end
			end
			x[i] = (b[i]-s) / diag
		end
	end
	return nothing
end

function haloexchange!(
	x::Vector{Tv},
	ghosts::Vector{Tv},
	sendmap::Dict{Ti, Vector{Ti}},
	recvmap::Dict{Ti, Vector{Ti}},
	sendbuf::Dict{Ti, Vector{Tv}},
	recvbuf::Dict{Ti, Vector{Tv}},
	comm::MPI.Comm,
) where {Tv, Ti}

	reqs = MPI.Request[]

	for (k, _) ∈ recvmap
		req = MPI.Irecv!(recvbuf[k], comm, reqs; source = k, tag = 0)
		push!(reqs, req)
	end

	for (k, v) ∈ sendmap
		buf = sendbuf[k]
		@inbounds for i in eachindex(v)
			buf[i] = x[v[i]]
		end
		req = MPI.Isend(buf, comm, reqs; dest = k, tag = 0)
		push!(reqs, req)
	end

	MPI.Waitall!(reqs)

	for (k, v) in recvmap
		buf = recvbuf[k]
		@inbounds for k in eachindex(v)
			ghosts[v[k]] = buf[k]
		end
	end
	return nothing
end

function CSR_mul_MPI!(y::Vector{Tv}, A::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, comm::MPI.Comm) where {Tv, Ti}
	A.m == length(x) || throw("length of input vector x, $(length(x)) != number of rows, $(A.m)")
	comm_rank = MPI.Comm_rank(comm)
	comm_size = MPI.Comm_size(comm)
	root      = 0

	MPI.Bcast!(x, comm)

	y_local = Vector{Tv}(undef, size(A, 2))

	z = zero(Tv)
	for i ∈ 1:size(A, 2)
		s = z
		for k in nzrange(A, i)
			j = A.rowval[k]
			v = A.nzval[k]
			s += v * x[j]
		end
		y_local[i] = s
	end
	N = MPI.Reduce(A.n, MPI.SUM, comm)
	if root == comm_rank
		N == length(y) || throw("length of output array y, $(length(y)) != number of columns, $N")
		sizes = compute_column_chunk(N, comm_size)
		y_sendbuf = VBuffer(y, sizes)
	else
		y_sendbuf = VBuffer(nothing)
	end
	MPI.Gatherv!(y_local, y_sendbuf, comm)
	return nothing
end

function residuals_MPI!(level::AMG_level_MPI{Tv, Ti}) where {Tv, Ti}
	A = level.A
	x = level.x_local
	b = level.b
	r = level.r

	CSR_mul!(r, A, x)
	r .= b .- r
	return nothing
end

function correction_MPI!(level::AMG_level_MPI{Tv, Ti}, xₗ₊₁::Vector{Tv}) where {Tv, Ti}
	r = level.r
	P = level.P
	x = level.x_local

	CSR_mul!(r, P, xₗ₊₁)
	x .+= r
	return nothing
end