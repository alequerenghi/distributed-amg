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
	recvmap::Dict{Int, Vector{Ti}}
	sendmap::Dict{Int, Vector{Ti}}
	Mₗ::SparseMatrixCSC{Tv, Ti}
	Mₒ::SparseMatrixCSC{Tv, Ti}
	ghosts::Vector{Tv}
	sendbufs::Dict{Ti, Vector{Tv}}
	recvbufs::Dict{Ti, Vector{Tv}}
end
function DofLayout(A::SparseMatrixCSC{Tv, Ti}, sizes::Vector{Ti}, perm_rows::Vector{Ti}, perm_cols::Vector{Ti}, comm::MPI.Comm) where {Tv, Ti}
	myrank = MPI.Comm_rank(comm)
	cs = cumsum([1; sizes])
	startᵢ = cs[myrank+1]
	stopᵢ = cs[myrank+2] - 1

	ghost_set = Set{Ti}()
	recvmap_set = Dict{Ti, Set{Ti}}()
	@inbounds for i in 1:A.n
		for k in nzrange(A, i)
			j = A.rowval[k]
			if j < startᵢ || j > stopᵢ
				push!(ghost_set, j)
				r = searchsortedlast(cs, j) - 1
				push!(get!(recvmap_set, r, Set{Ti}()), j)
			end
		end
	end
	ghost_map = Dict{Ti, Ti}(gid => Ti(idx) for (idx, gid) ∈ enumerate(sort!(collect(ghost_set))))

	Mₗ, Mₒ = separate_local_ghosts(A, ghost_map, startᵢ, stopᵢ)

	Mₗ = Mₗ[perm_cols, perm_rows]
	Mₒ = Mₒ[:, perm_rows]

	recvmap = Dict{Ti, Vector{Ti}}(k => collect(v) for (k, v) ∈ recvmap_set)
	sendmap = build_sendmap(recvmap, startᵢ, comm)
	perm_inv = invperm(perm_cols)
	for v ∈ values(sendmap)
		for i ∈ eachindex(v)
			@inbounds v[i] = perm_inv[v[i]]
		end
	end
	for v ∈ values(recvmap)
		for i ∈ eachindex(v)
			@inbounds v[i] = ghost_map[v[i]]
		end
	end

	ghosts = Vector{Tv}(undef, size(Mₒ, 1))
	sendbufs = Dict{Ti, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in sendmap)
	recvbufs = Dict{Ti, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in recvmap)

	return DofLayout{Tv, Ti}(recvmap, sendmap, Mₗ, Mₒ, ghosts, sendbufs, recvbufs)
end

function separate_local_ghosts(A::SparseMatrixCSC{Tv, Ti}, ghost_map, start, stop) where {Tv, Ti}
	N_ghosts    = count(j -> j < start || j > stop, A.rowval)
	local_count = nnz(A) - N_ghosts
	Id          = Vector{Ti}(undef, local_count)
	Jd          = Vector{Ti}(undef, local_count)
	Vd          = Vector{Tv}(undef, local_count)
	Io          = Vector{Ti}(undef, N_ghosts)
	Jo          = Vector{Ti}(undef, N_ghosts)
	Vo          = Vector{Tv}(undef, N_ghosts)
	iₒ        = 1
	iₗ        = 1
	@inbounds for i ∈ 1:size(A, 2)
		for k ∈ nzrange(A, i)
			j   = A.rowval[k]
			val = A.nzval[k]
			if j >= start && j <= stop
				Id[iₗ] = j - start + 1
				Jd[iₗ] = i
				Vd[iₗ] = val
				iₗ += 1
			else
				Io[iₒ] = ghost_map[j]
				Jo[iₒ] = i
				Vo[iₒ] = val
				iₒ += 1
			end
		end
	end
	N_local = stop - start + 1
	N_ghost = length(ghost_map)

	Mₗ = sparse(Id, Jd, Vd, N_local, size(A, 2))
	Mₒ = sparse(Io, Jo, Vo, N_ghost, size(A, 2))
	return Mₗ, Mₒ
end

function build_sendmap(recvmap::Dict{Ti, Vector{Ti}}, start::Integer, comm::MPI.Comm) where {Ti}
	send_counts = zeros(Ti, MPI.Comm_size(comm))
	for (k, v) ∈ recvmap
		send_counts[k+1] = length(v)
	end
	MPI.Alltoall!(UBuffer(send_counts, 1), comm)
	reqs = MPI.Request[]
	for (k, v) ∈ recvmap
		push!(reqs, MPI.Isend(v, comm; dest = k))
	end
	sendmap = Dict{Int, Vector{Ti}}()
	for (i, counts) ∈ enumerate(send_counts)
		if counts > 0
			buf = Vector{Ti}(undef, counts)
			sendmap[i-1] = buf
			push!(reqs, MPI.Irecv!(buf, comm; source = i-1))
		end
	end
	MPI.Waitall!(reqs)
	for v ∈ values(sendmap)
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
	layout    = DofLayout(A, sizes, perm, perm, comm)
	layoutᵣ = DofLayout(Pᵀ, sizes, permₙ, perm, comm)
	layoutᵧ = DofLayout(P, sizesₙ, perm, permₙ, comm)
	layoutₛ = DofLayout(M, sizes, perm, perm, comm)
	x         = Vector{Tv}(undef, A.n)
	b         = similar(x)
	r         = similar(x)
    Md = Md[perm]

	return AMG_level_MPI(x, b, r, perm, Md, N_interior, layout, layoutₛ, layoutᵣ, layoutᵧ)
end

struct AMG_data_MPI{Tv, Ti}
	n_levels::Integer
	levels::Vector{AMG_level_MPI{Tv, Ti}}
	A₀::Union{Nothing, SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}}
	x::Union{Nothing, Vector{Tv}}
	b::Union{Nothing, Vector{Tv}}
  sort_vec::Union{Nothing, Vector{Ti}}
	perm::Vector{Ti}
end
function AMG_data_MPI(levels::Vector{AMG_level_MPI{Tv, Ti}}, A₀::Union{SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}, Nothing}, sort_perm::Union{Nothing, Vector{Ti}}, perm::Vector{Ti}) where {Tv, Ti}
	if isnothing(A₀)
		x = nothing
		b = nothing
	else
		x = Vector{Tv}(undef, size(A₀, 2))
		b = similar(x)
	end
	return AMG_data_MPI{Tv, Ti}(length(levels), levels, A₀, x, b, sort_perm, perm)
end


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
