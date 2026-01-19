using SparseArrays, MPI

# def hypre_hybrid_gs(A_diag, A_offd, b,
# 					x_local, x_ghost,
# 					interior, interface,
# 					send_map, recv_map, comm,
# 					forward=True):
function hybridgs(
	A::SparseMatrixCSC{Tv, Ti},
	b::Vector{Tv},
	x::Vector{Tv},
	ghosts::Vector{Tv},
	interior::Vector{Ti},
	interface::Vector{Ti},
	sendmap,
	recvmap,
	owner::Vector{Ti},
	comm::MPI.Comm,
) where {Tv, Ti}

	sendbuf = Dict{Ti, Vector{Tv}}()
	recvbuf = Dict{Ti, Vector{Tv}}()

	for (k, v) ∈ sendmap
		sendbuf[k] = Vector{Tv}(undef, length(v))
	end

	for (k, v) ∈ recvmap
		recvbuf[k] = Vector{Tv}(undef, length(v))
	end

	commrank = MPI.Comm_rank(comm)

	haloexchange!(x, ghosts, sendmap, recvmap, sendbuf, recvbuf, comm)

	for i in interior
		diag = zero(Tv)
		s    = zero(Tv)
		for k ∈ nzrange(A, i)
			j  = A.rowval[k]
			nz = A.nzval[k]
			if i == j
				diag = nz
			elseif owner[j] == commrank
				s += nz * x[j]
			else
				s += nz * ghosts[j]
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
			if i == j
				diag = nz
			elseif owner[j] == commrank
				s += nz * x[j]
			else
				s += nz * ghosts[j]
			end
		end
		x[i] = (b[i]-s) / diag
	end
	return nothing
end

function haloexchange!(
	x::Vector{Tv},
	ghosts::Vector{Tv},
	sendmap,
	recvmap::Dict{Ti, Vector{Ti}},
	sendbuf,
	recvbuf,
	comm::MPI.Comm,
) where {Tv, Ti}

	reqs = MPI.Request[]

	for (k, _) ∈ recvmap
		req = MPI.Irecv!(recvbuf, comm, reqs; source = k)
		push!(reqs, req)
	end

	for (k, v) ∈ sendmap
		buf = sendbuf[k]
		@inbounds for k in eachindex(v)
			buf[k] = x[v[k]]
		end
		req = MPI.Isend(v, comm, reqs; dest = k)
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
