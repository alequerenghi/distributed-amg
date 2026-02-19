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
function DofLayout(A::SparseMatrixCSC{Tv, Ti}, sizes::Vector{Ti}, perm_rows::Vector{Ti}, perm_cols::Vector{Ti}, comm::MPI.Comm) where {Tv, Ti}
	myrank = MPI.Comm_rank(comm)
	cs = cumsum([1; sizes])
	start = cs[myrank+1]
	stop = cs[myrank+2] - 1

	ghost_set = Set{Ti}()
	recvmap_set = Dict{Ti, Set{Ti}}()
	for i in 1:A.n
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
	M_local, M_ghost = separate_local_ghosts(A, ghost_map, start, stop)

	Mₗₚ = M_local[perm_cols, perm_rows]
	Mₒₚ = M_ghost[:, perm_rows]
	# for i in 0:2
	# 	if i == myrank
	# 		show(stdout, "text/plain", Mₒₚ)
	# 		println("\n")
	# 		show(stdout, "text/plain", M_ghost)
	# 		println("\n")
	# 	end
	# 	MPI.Barrier(comm)
	# end
	recvmap = Dict{Ti, Vector{Ti}}()
	for (k, v) ∈ recvmap_set
		recvmap[k] = collect(v)
	end
	sendmap = build_sendmap(recvmap, start, comm)
	perm_inv = invperm(perm_cols)
	for (_, v) ∈ sendmap
		@inbounds for i ∈ eachindex(v)
			v[i] = perm_inv[v[i]]
		end
	end

	# print maps so that i can see if they are right
	ghosts = Vector{Tv}(undef, size(M_ghost, 1))
	sendbufs = Dict{Ti, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in sendmap)
	recvbufs = Dict{Ti, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in recvmap)

	return DofLayout{Tv, Ti}(ghost_map, recvmap, sendmap, Mₗₚ, Mₒₚ, ghosts, sendbufs, recvbufs)
end

function separate_local_ghosts(A::SparseMatrixCSC{Tv, Ti}, ghost_map, start, stop) where {Tv, Ti}
	👻_count = 0
	for i in 1:size(A, 2)
		for k in nzrange(A, i)
			j = A.rowval[k]
			if j < start || j > stop
				👻_count += 1
			end
		end
	end

	Id = Vector{Ti}(undef, length(A.nzval) - 👻_count)
	Jd = Vector{Ti}(undef, length(A.nzval) - 👻_count)
	Vd = Vector{Tv}(undef, length(A.nzval) - 👻_count)

	Io = Vector{Ti}(undef, 👻_count)
	Jo = Vector{Ti}(undef, 👻_count)
	Vo = Vector{Tv}(undef, 👻_count)
	iₒ = 1
	iₗ = 1
	for i ∈ 1:size(A, 2)
		for k ∈ nzrange(A, i)
			j   = A.rowval[k]
			val = A.nzval[k]
			if j >= start && j <= stop
				Id[iₗ] = j - start + 1  # Col index is now 1..N_local
				Jd[iₗ] = i        # Row index (Local 1..Rows) is unchanged
				Vd[iₗ] = val
				iₗ += 1
			else
				Io[iₒ] = ghost_map[j]  # Col index is now 1..N_ghost
				Jo[iₒ] = i
				Vo[iₒ] = val
				iₒ += 1
			end
		end
	end
	N_local = stop - start + 1
	N_ghost = length(ghost_map)

	M_local = sparse(Id, Jd, Vd, N_local, size(A, 2))
	M_ghost = sparse(Io, Jo, Vo, N_ghost, size(A, 2))
	return M_local, M_ghost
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
	perm::Vector{Ti}
	Md::Vector{Tv}
	N_interior::Ti
	layout::DofLayout{Tv, Ti}
	layoutₛ::DofLayout{Tv, Ti}
	layoutᵣ::DofLayout{Tv, Ti}
	layoutᵧ::DofLayout{Tv, Ti}
end
function AMG_level_MPI(
	A::SparseMatrixCSC{Tv, Ti},
	P::SparseMatrixCSC{Tv, Ti},
	Pᵀ::SparseMatrixCSC{Tv, Ti},
	M::SparseMatrixCSC{Tv, Ti},
	Md::Vector{Tv},
	sizes::Vector{Ti},
	sizesₙ::Vector{Ti},
	perm::Vector{Ti},
	permₙ::Vector{Ti},
	N_interior::Ti,
	comm::MPI.Comm,
) where {Tv, Ti}
	layout = DofLayout(A, sizes, perm, perm, comm)
	layoutᵣ = DofLayout(Pᵀ, sizes, permₙ, perm, comm)
	layoutᵧ = DofLayout(P, sizesₙ, perm, permₙ, comm)
	layoutₛ = DofLayout(M, sizes, perm, perm, comm)
	x = Vector{Tv}(undef, A.n)
	b = similar(x)
	r = similar(x)

	return AMG_level_MPI(x, b, r, perm, Md, N_interior, layout, layoutₛ, layoutᵣ, layoutᵧ)
end

struct AMG_data_MPI{Tv, Ti}
	n_levels::Int
	levels::Vector{AMG_level_MPI{Tv, Ti}}
	A₀::Union{Nothing, SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}}
	perm::Vector{Ti}
	function AMG_data_MPI{Tv, Ti}(
		levels::Vector{AMG_level_MPI{Tv, Ti}},
		A₀::Union{SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}, Nothing},
		perm::Vector{Ti},
	) where {Tv, Ti}
		n_levels = length(levels)
		return new(n_levels, levels, A₀, perm)
	end
end
AMG_data_MPI(levels::Vector{AMG_level_MPI{Tv, Ti}}, A₀::Union{Nothing, SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}}, perm::Vector{Ti}) where {Tv, Ti} =
	AMG_data_MPI{Tv, Ti}(levels, A₀, perm)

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
