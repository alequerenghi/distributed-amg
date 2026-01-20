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

function dofowner!(owner::Vector{Int}, comm::MPI.Comm)
	P = MPI.Comm_size(comm)

	base, rem = divrem(length(owner), P)

	for j ∈ 0:(length(owner)-1)
		if j < (base + 1) * rem
			owner[j+1] = j ÷ (base + 1)
		else
			owner[j+1] = rem + (j - (base + 1) * rem) ÷ base
		end
	end
	return nothing
end

function rank_start(r::Int, N::Int, comm::MPI.Comm)
	P    = MPI.Comm_size(comm)
	base = N ÷ P
	rem  = N % P

	if r < rem
		return r * (base + 1) + 1
	else
		return rem * (base + 1) + (r - rem) * base + 1
	end
end

function rank_ndofs(r::Int, N::Int, comm::MPI.Comm)
	P = MPI.Comm_size(comm)
	base, rem = divrem(N, P)
	return r < rem ? base + 1 : base
end

function build_local_to_global(N::Int, comm::MPI.Comm)
	r     = MPI.Comm_rank(comm)
	start = rank_start(r, N, comm)
	nloc  = rank_ndofs(r, N, comm)

	return collect(start:(start+nloc-1))
end

struct DofLayout{Ti}
	ghosts_idx::Dict{Ti, Ti}
	recvmap::Dict{Int, Vector{Ti}}
	sendmap::Dict{Int, Vector{Ti}}
	local_to_global::Vector{Ti}
	global_to_local::Dict{Ti, Ti}
	owner::Vector{Int}
end
function DofLayout(A::SparseMatrixCSC{Tv, Ti}, comm::MPI.Comm) where {Tv, Ti}
	N = A.m
	myrank = MPI.Comm_rank(comm)
	owner = Vector{Int}(undef, N)
	ltg = build_local_to_global(N, comm)
	gtl = Dict{Ti, Ti}()
	dofowner!(owner, comm)
	for (i, v) ∈ enumerate(ltg)
		gtl[v] = i
	end
	# Dictionary maps owner to ghost DOFs
	recvmap_global = Dict{Int, Set{Ti}}()
	for i ∈ 1:A.n
		for k in nzrange(A, i)
			j = A.rowval[k]
			r = owner[j]
			if r ≠ myrank
				push!(get!(recvmap_global, r, Set{Ti}()), j)
			end
		end
	end

	n_ghosts = 1
	# Maps global index to the index in $ghosts 
	ghosts_idx = Dict{Ti, Ti}()

	for (_, gset) ∈ recvmap_global
		for g ∈ gset
			if !haskey(ghosts_idx, g)
				ghosts_idx[g] = n_ghosts
				n_ghosts += 1
			end
		end
	end
	# Map ghost indices to local values
	recvmap = Dict{Ti, Vector{Ti}}()
	for (k, v) ∈ recvmap_global
		buf = Vector{Ti}(undef, length(v))
		for (i, j) ∈ enumerate(v)
			buf[i] = j
		end
		recvmap[k] = buf
	end
	# Map local index to owner
	sendmap = build_sendmap(recvmap, comm)

	return DofLayout{Ti}(ghosts_idx, recvmap, sendmap, ltg, gtl, owner)
end
function build_sendmap(recvmap::Dict{Ti, Vector{Ti}}, comm::MPI.Comm) where {Ti}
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

	return sendmap
end

struct AMG_level_MPI{Tv, Ti}
	A::SparseMatrixCSC{Tv, Ti}
	P::SparseMatrixCSC{Tv, Ti}
	Pᵀ::SparseMatrixCSC{Tv, Ti}
	x::Vector{Tv}
	b::Vector{Tv}
	r::Vector{Tv}
	x_ghosts::Vector{Tv}
	r_ghosts::Vector{Tv}
	c_ghosts::Vector{Tv}
	interior::Vector{Ti}
	interface::Vector{Ti}
	layout::DofLayout{Ti}
	layoutᵣ::DofLayout{Ti}
	layoutᵧ::DofLayout{Ti}
end
function AMG_level_MPI(
	A::SparseMatrixCSC{Tv, Ti},
	P::SparseMatrixCSC{Tv, Ti},
	Pᵀ::SparseMatrixCSC{Tv, Ti},
	comm::MPI.Comm,
) where {Tv, Ti}

	myrank = MPI.Comm_rank(comm)
	layout = DofLayout(A, comm)
	layoutᵣ = DofLayout(Pᵀ, comm)
	layoutᵧ = DofLayout(P, comm)
	interior = Ti[]
	interface = Ti[]
	for i ∈ 1:A.n
		isinterface = false
		for k ∈ nzrange(A, i)
			j = A.rowval[k]
			if layout.owner[j] ≠ myrank
				isinterface = true
			end
		end
		if isinterface
			push!(interface, convert(Ti, i))
		else
			push!(interior, convert(Ti, i))
		end
	end
	x = Vector{Tv}(undef, A.n)
	b = similar(x)
	r = similar(x)
	x_ghosts = Vector{Tv}(undef, length(layout.ghosts_idx))
	r_ghosts = Vector{Tv}(undef, length(layoutᵣ.ghosts_idx))
	c_ghosts = Vector{Tv}(undef, length(layoutᵧ.ghosts_idx))

	return AMG_level_MPI(A, P, Pᵀ, x, b, r, x_ghosts, r_ghosts, c_ghosts, interior, interface, layout, layoutᵣ, layoutᵧ)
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
