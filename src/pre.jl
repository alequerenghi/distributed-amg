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

struct DofLayout{Ti}
	localtoglobal :: Vector{Ti}
	globaltolocal :: Vector{Ti}
	ghosttolocal  :: Vector{Ti}
	owner         :: Vector{Ti}
end
DofLayout(ltg::Vector{Ti}, gtl::Vector{Ti}, ghtl::Vector{Ti}, owner::Vector{Ti}) where {Ti} = DofLayout{Ti}(ltg, gtl, ghtl, owner)


struct AMG_level_MPI{Tv, Ti}
	A         :: SparseMatrixCSC{Tv, Ti}
	P         :: SparseMatrixCSC{Tv, Ti}
	Pᵀ      :: SparseMatrixCSC{Tv, Ti}
	x_local   :: Vector{Tv}
	x_ghosts  :: Vector{Tv}
	b         :: Vector{Tv}
	r         :: Vector{Tv}
	interior  :: Vector{Ti}
	interface :: Vector{Ti}
	sendmap   :: Dict{Ti, Vector{Ti}}
	recvmap   :: Dict{Ti, Vector{Ti}}
	layout    :: DofLayout{Ti}
	function AMG_level_MPI{Tv, Ti}(
		A::SparseMatrixCSC{Tv, Ti},
		P::SparseMatrixCSC{Tv, Ti},
		Pᵀ::SparseMatrixCSC{Tv, Ti},
		localtoglobal::Vector{Ti},
		owner::Vector{Ti},
		commrank::Integer,
	) where {Tv, Ti}

		# Build inverse dictionary
		globaltolocal = Dict{Ti, Ti}
		for (li, gi) ∈ enumerate(localtoglobal)
			globaltolocal[gi] = li
		end

		interface = Ti[]
		interior = Ti[]

		# Dictionary maps owner to ghost DOFs
		recvmap_global = Dict{Ti, Set{Ti}}()
		nlocal = length(localtoglobal)

		for i ∈ 1:nlocal
			isinterface=false
			for k in nzrange(A, i)
				j = A.rowval[k]
				r = owner[j]
				if r ≠ commrank
					isinterface=true
					push!(get!(recvmap_global, r, Set{Ti}()), j)
				end
			end
			# Classify local indices either as interior or interface
			if isinterface
				push!(interface, i)
			else
				push!(interior, i)
			end
		end

		ghosts = Ti[]
		# Maps global index to the index in $ghosts 
		ghosttolocal = Dict{Ti, Ti}()

		for (_, gset) ∈ recvmap_global
			for g ∈ gset
				if !haskey(ghosttolocal, g)
					push!(ghosts, g)
					ghosttolocal[g] = length(ghosts)
				end
			end
		end

		# Map ghost indices to local values
		recvmap = Dict{Ti, Vector{Ti}}()
		for (k, v) ∈ recvmap_global
			buf = Vector{Ti}(undef, length(v))
			for (i, j) ∈ enumerate(v)
				buf[i] = ghosttolocal[j]
			end
			recvmap[k]=buf
		end

		# Map local index to owner
		sendmap = Dict{Ti, Vector{Ti}}()

		for i ∈ interface
			for k ∈ nzrange(A, i)
				j = A.rowval[k]
				r = owner[j]
				if r≠commrank
					push!(get!(sendmap, r, Ti[]), i)
				end
			end
		end

		for (k, v) ∈ sendmap
			sendmap[k] = unique(v)
		end

		x_locals = Vector{Tv}(undef, nlocal)
		x_ghosts = Vector{Tv}(undef, length(ghosts))
		b = Vector{Tv}(undef, nlocal)
		r = Vector{Tv}(undef, nlocal)

		layout = DofLayout(
			localtoglobal,
			globaltolocal,
			ghosttolocal,
			owner,
		)

		return new(
			A,
			P,
			Pᵀ,
			x_locals,
			x_ghosts,
			b,
			r,
			interior,
			interface,
			sendmap,
			recvmap,
			layout,
		)
	end
end
AMG_level_MPI(A::SparseMatrixCSC{Tv, Ti}, P::SparseMatrixCSC{Tv, Ti}, Pᵀ::SparseMatrixCSC{Tv, Ti}, M::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti} = AMG_level_MPI{Tv, Ti}(A, P, Pᵀ, M)

struct AMG_data_MPI{Tv, Ti}
	n_levels :: Int
	levels   :: Vector{AMG_level{Tv, Ti}}
	A₀     :: SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}
	function AMG_data_MPI{Tv, Ti}(
		levels::Vector{AMG_level_MPI{Tv, Ti}},
		A₀::Union{SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}, Nothing},
	) where {Tv, Ti}
		n_levels = length(levels)
		return new(n_levels, levels, A₀)
	end
end
AMG_data(levels::Vector{AMG_level_MPI{Tv, Ti}}, A₀::Union{Nothing, SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}}) where {Tv, Ti} = AMG_data{Tv, Ti}(levels, A₀)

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
