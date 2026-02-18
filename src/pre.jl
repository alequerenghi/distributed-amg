struct AMG_level{Tv, Ti}
	A::SparseMatrixCSC{Tv, Ti}
	M::SparseMatrixCSC{Tv, Ti}
	Md::Vector{Tv}
	P::SparseMatrixCSC{Tv, Ti}
	Pᵀ::SparseMatrixCSC{Tv, Ti}
	x::Vector{Tv}
	xJacobi::Vector{Tv}
	b::Vector{Tv}
	r::Vector{Tv}
	function AMG_level{Tv, Ti}(A::SparseMatrixCSC{Tv, Ti}, P::SparseMatrixCSC{Tv, Ti}, ω::Tv) where {Tv, Ti}
		N = size(A, 2)
		x = zeros(Tv, N)
		xJacobi = zeros(Tv, N)
		b = zeros(Tv, N)
		r = zeros(Tv, N)
		Pᵀ = sparse(P')
		M, Md = smoother_op(A, ω)
		return new(A, M, Md, P, Pᵀ, x, xJacobi, b, r)
	end
end
AMG_level(A::SparseMatrixCSC{Tv, Ti}, P::SparseMatrixCSC{Tv, Ti}, ω::Tv) where {Tv, Ti} = AMG_level{Tv, Ti}(A, P, ω)

struct AMG_data{Tv, Ti}
	n_levels::Int
	levels::Vector{AMG_level{Tv, Ti}}
	A₀::SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}
	function AMG_data{Tv, Ti}(levels::Vector{AMG_level{Tv, Ti}}, A₀::SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}) where {Tv, Ti}
		n_levels = length(levels)
		return new(n_levels, levels, A₀)
	end
end
AMG_data(levels::Vector{AMG_level{Tv, Ti}}, A₀::SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}) where {Tv, Ti} = AMG_data{Tv, Ti}(levels, A₀)

struct DofLayout{Tv, Ti}
	ghosts_idx::Dict{Ti, Ti}
	recvmap::Dict{Int, Vector{Ti}}
	sendmap::Dict{Int, Vector{Ti}}
	M_local::SparseMatrixCSC{Tv, Ti}
	M_ghost::SparseMatrixCSC{Tv, Ti}
	ghosts::Vector{Tv}
	sendbufs::Dict{Ti, Vector{Tv}}
	recvbufs::Dict{Ti, Vector{Tv}}
end
function DofLayout(A::SparseMatrixCSC{Tv, Ti}, sizes::Vector{Ti}, comm::MPI.Comm) where {Tv, Ti}
	myrank = MPI.Comm_rank(comm)
	cs = cumsum([1; sizes])
	start = cs[myrank+1]
	stop = cs[myrank+2] - 1
	rows = size(A, 2)


	ghost_set = Set{Ti}()
	recvmap_set = Dict{Ti, Set{Ti}}()
	for i in 1:rows
		for k in nzrange(A, i)
			j = A.rowval[k] # This is the Column index (Unknown)

			# If it is NOT in my local range, it is a ghost
			if j < start || j > stop
				push!(ghost_set, j)
				r = searchsortedlast(cs, j) - 1
				push!(get!(recvmap_set, r, Set{Ti}()), j)
			end
		end
	end
	ghosts_idx = sort(collect(ghost_set))
	ghost_map = Dict{Ti, Ti}()
	for (idx, gid) in enumerate(ghosts_idx)
		ghost_map[gid] = idx
	end

	# --- Step 2: Build A_diag and A_off ---
	Id = Vector{Ti}()
	Jd = Vector{Ti}()
	Vd = Vector{Tv}()

	Io = Vector{Ti}()
	Jo = Vector{Ti}()
	Vo = Vector{Tv}()
	for i in 1:rows
		for k in nzrange(A, i)
			j_global = A.rowval[k]
			val = A.nzval[k]

			if j_global >= start && j_global <= stop
				j_local = j_global - start + 1
				push!(Id, j_local)  # Col index is now 1..N_local
				push!(Jd, i)        # Row index (Local 1..Rows) is unchanged
				push!(Vd, val)
			else
				j_ghost = ghost_map[j_global]
				push!(Io, j_ghost)  # Col index is now 1..N_ghost
				push!(Jo, i)
				push!(Vo, val)
			end
		end
	end
	N_local = stop - start + 1
	N_ghost = length(ghosts_idx)

	M_local = sparse(Id, Jd, Vd, N_local, rows)
	M_ghost = sparse(Io, Jo, Vo, N_ghost, rows)

	recvmap = Dict{Ti, Vector{Ti}}()
	for (k, v) ∈ recvmap_set
		recvmap[k] = collect(v)
	end
	sendmap = build_sendmap(recvmap, start, comm)

	# print maps so that i can see if they are right
	ghosts = Vector{Tv}(undef, N_ghost)
	sendbufs = Dict{Ti, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in sendmap)
	recvbufs = Dict{Ti, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in recvmap)

	return DofLayout{Tv, Ti}(ghost_map, recvmap, sendmap, M_local, M_ghost, ghosts, sendbufs, recvbufs)
end

function build_sendmap(recvmap::Dict{Ti, Vector{Ti}}, start::Integer, comm::MPI.Comm) where {Ti}
	send_counts = zeros(Int, MPI.Comm_size(comm))
	for (k, v) ∈ recvmap
		send_counts[k+1] = length(v)
	end

	MPI.Alltoall!(UBuffer(send_counts, 1), comm)

	reqs = MPI.Request[]
	for (k, v) ∈ recvmap
		push!(reqs, MPI.Isend(v, comm; dest = k))
	end

	sendmap = Dict{Int, Vector{Ti}}()
	for (idx, counts) ∈ enumerate(send_counts)
		if counts > 0
			buf = Vector{Ti}(undef, counts)
			sendmap[idx-1] = buf
			push!(reqs, MPI.Irecv!(buf, comm; source = idx-1))
		end
	end

	MPI.Waitall!(reqs)
	for (_, v) ∈ sendmap
		v .-= start - 1
	end

	return sendmap
end

struct AMG_level_MPI{Tv, Ti}
	x::Vector{Tv}
	b::Vector{Tv}
	r::Vector{Tv}
	interior::Vector{Ti}
	interface::Vector{Ti}
	layout::DofLayout{Tv, Ti}
	layoutᵣ::DofLayout{Tv, Ti}
	layoutᵧ::DofLayout{Tv, Ti}
end
function AMG_level_MPI(
	A::SparseMatrixCSC{Tv, Ti},
	P::SparseMatrixCSC{Tv, Ti},
	Pᵀ::SparseMatrixCSC{Tv, Ti},
	sizes::Vector{Ti},
	sizesₙ::Vector{Ti},
	comm::MPI.Comm,
) where {Tv, Ti}
	myrank = MPI.Comm_rank(comm)
	cs = cumsum(sizes)

	start = myrank > 0 ? cs[myrank]+1 : 1
	stop = cs[myrank+1]
	rows = size(A, 2)

	interior = Vector{Ti}()
	interface = Vector{Ti}()
	for i ∈ 1:A.n
		isinterface = false
		for k ∈ nzrange(A, i)
			j = A.rowval[k]
			if j < start || j > stop
				isinterface = true
				break
			end
		end
		if isinterface
			push!(interface, i)
		else
			push!(interior, i)
		end
	end

	layout = DofLayout(A, sizes, comm)
	layoutᵣ = DofLayout(Pᵀ, sizes, comm)
	layoutᵧ = DofLayout(P, sizesₙ, comm)
	x = Vector{Tv}(undef, A.n)
	b = similar(x)
	r = similar(x)

	return AMG_level_MPI(x, b, r, interior, interface, layout, layoutᵣ, layoutᵧ)
end

struct AMG_data_MPI{Tv, Ti}
	n_levels::Int
	levels::Vector{AMG_level_MPI{Tv, Ti}}
	A₀::Union{Nothing, SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}}
	function AMG_data_MPI{Tv, Ti}(
		levels::Vector{AMG_level_MPI{Tv, Ti}},
		A₀::Union{SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}, Nothing},
	) where {Tv, Ti}
		n_levels = length(levels)
		return new(n_levels, levels, A₀)
	end
end
AMG_data_MPI(levels::Vector{AMG_level_MPI{Tv, Ti}}, A₀::Union{Nothing, SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}}) where {Tv, Ti} =
	AMG_data_MPI{Tv, Ti}(levels, A₀)

function AMG_size(AMG)
	s = Base.summarysize(AMG.A₀)
	for l in eachindex(AMG.levels)
		s += Base.summarysize(AMG.levels[l])
	end
	return s
end

function nzr(A::SparseMatrixCSC{Tv, Ti}, i::Ti) where {Tv, Ti}
	u = one(Ti)
	return A.colptr[i]:(A.colptr[i+u]-u)
end



function rowrange(A::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
	return one(Ti):convert(Ti, A.m)
end
