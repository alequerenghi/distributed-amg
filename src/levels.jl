using SparseArrays

function smoother_op(A::SparseMatrixCSC{Tv, Ti}, ω::Tv) where {Tv, Ti}
	M = deepcopy(A)
	Md = Vector{Tv}(undef, A.m)
	u = one(Tv)
	for i ∈ rowrange(A)
		aᵢᵢ = u
		nzᵢ = nzr(A, i)
		for k ∈ nzᵢ
			j = A.rowval[k]
			if i == j
				aᵢᵢ = A.nzval[k]
				M.nzval[k] = u - ω
			end
		end
		for k ∈ nzᵢ
			j = A.rowval[k]
			v = A.nzval[k]
			if i != j
				M.nzval[k] = -v * ω / aᵢᵢ
			end
		end
		Md[i] = ω / aᵢᵢ
	end
	return M, Md
end

"Sparse identity matrix of size n"
speye(::Type{Tv}, ::Type{Ti}, n) where {Tv, Ti} = sparse(convert.(Ti, 1:n), convert.(Ti, 1:n), ones(Tv, n))

"Solve first iteration cycle of AMG"
function AMG_initialize(A::SparseMatrixCSC{Tv, Ti}, θ, ω; interpolation_flag = 1, n_levels = 5)::AMG_data{Tv, Ti} where {Tv, Ti}

	θ = convert(Tv, abs(θ))
	ω = convert(Tv, abs(ω))

	levels = Vector{AMG_level{Tv, Ti}}(undef, 0)
	Al = A
	l = 1
	coarse_condition = true
	A₀ = 0
	while coarse_condition
		node_status = CF_splitting(Al, θ)
		if interpolation_flag == 1
			Pl = direct_interpolation_from_CF(Al, node_status, θ)
		elseif interpolation_flag == 2
			Pl = standard_interpolation_from_CF(Al, node_status, θ)
		elseif interpolation_flag == 3
			Pl = direct_interpolation_EPT_from_CF(Al, node_status, θ)
		elseif interpolation_flag == 4
			Pl = standard_interpolation_EPT_from_CF(Al, node_status, θ)
		end
		push!(levels, AMG_level(Al, Pl, ω))
		NF = size(Al, 1)
		Al = Pl * Al * levels[l].Pᵀ
		NC = size(Al, 1)
		#coarse_condition = NC > 200
		coarse_condition = l < n_levels
		if !coarse_condition
			Al = sparse(Al')
			Al = SparseMatrixCSC{Tv, Ti}(size(Al, 1), size(Al, 2), convert.(Ti, Al.colptr), convert.(Ti, Al.rowval), Al.nzval)
			A₀ = lu(Al)
			Al = speye(Tv, Ti, NC) # <========================================= matrice di comodo non cmq utilizzata se risolvo LU all'ultimo livello
			push!(levels, AMG_level(Al, Al, ω))
		end
		@printf("Level %2d, F/C = %7d/%d (%.1f)\n", l, NF, NC, NF / NC)
		l = l + 1
	end
	return AMG_data(levels, A₀)
end

function scatter_levels(amg::Union{AMG_data, Nothing}, comm::MPI.Comm)
	comm_rank = MPI.Comm_rank(comm)
	root = 0

	if root == comm_rank
		dtypes = get_types(amg)
	else
		dtypes = ()
	end

	Tv, Ti = MPI.bcast(dtypes, comm)

	if root == comm_rank
		n_levels = length(amg.levels)
	else
		n_levels = 0
	end
	n_levels = MPI.Bcast(n_levels, root, comm)
	levels   = Vector{AMG_level_MPI{Tv, Ti}}(undef, 0)

	for l ∈ 1:n_levels
		if root == comm_rank
			A = amg.levels[l].A
			P = amg.levels[l].P
			Pᵀ = amg.levels[l].Pᵀ
			M = amg.levels[l].M
		else
			A = nothing
			P = nothing
			Pᵀ = nothing
			M = nothing
		end
		A = scatterv_spm(A, comm, Tv, Ti)
		P = scatterv_spm(P, comm, Tv, Ti)
		Pᵀ = scatterv_spm(Pᵀ, comm, Tv, Ti)
		M = scatterv_spm(M, comm, Tv, Ti)

		push!(levels, AMG_level_MPI(A, P, Pᵀ, M))
	end
	return levels
end

function scatterv_spm(A::Union{SparseMatrixCSC, Nothing}, comm::MPI.Comm, Tv::DataType, Ti::DataType)
	comm_rank = MPI.Comm_rank(comm)
	comm_size = MPI.Comm_size(comm)
	root      = 0

	if root == comm_rank
		lengths = [A.m, A.n]
	else
		lengths = Vector{Ti}(undef, 2)
	end

	MPI.Bcast!(lengths, comm)
	M, N = lengths

	# BCAST A
	if comm_rank == root
		sreqs = MPI.MultiRequest(comm_size-1)
		for i ∈ 1:(comm_size-1)
			send_range  = myrange(N, comm_size, i+1)
			start, stop = send_range.start, send_range.stop
			MPI.Isend(A.colptr[start:(stop+1)], comm, sreqs[i]; dest = i)
		end
		MPI.Waitall(sreqs)
		vals_sizes     = compute_col_ranges(A.colptr, comm_size)
		sizes_sendbuf  = UBuffer(vals_sizes, 1)
		rowval_sendbuf = VBuffer(A.rowval, vals_sizes)
		nzval_sendbuf  = VBuffer(A.nzval, vals_sizes)
		q, r           = divrem(N, comm_size)
		colptrs        = A.colptr[1:(r==0 ? q+1 : q+2)]
	else
		colptrs        = MPI.Recv!(Vector{Ti}(undef, length(myrange(N, comm_size, comm_rank+1))+1), comm; source = root)
		sizes_sendbuf  = UBuffer(nothing)
		rowval_sendbuf = VBuffer(nothing)
		nzval_sendbuf  = VBuffer(nothing)
	end
	rowval_size = MPI.Scatter(sizes_sendbuf, Ti, comm)
	rowvals     = MPI.Scatterv!(rowval_sendbuf, Vector{Ti}(undef, rowval_size), comm)
	nzvals      = MPI.Scatterv!(nzval_sendbuf, Vector{Tv}(undef, rowval_size), comm)

	colptrs .-= minimum(colptrs) - 1
	A = SparseMatrixCSC{Tv, Ti}(M, length(colptrs)-1, colptrs, rowvals, nzvals)
	return A
end

struct DofLayout{Ti}
	localtoglobal::Vector{Ti}
	globaltolocal::Vector{Ti}
	ghosttolocal::Vector{Ti}
	owner::Vector{Ti}
end
DofLayout(ltg::Vector{Ti}, gtl::Vector{Ti}, ghtl::Vector{Ti}, owner::Vector{Ti}) where {Ti} = DofLayout{Ti}(ltg::Vector{Ti}, gtl::Vector{Ti}, ghtl::Vector{Ti}, owner::Vector{Ti}) where {Ti}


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

		interior = Ti[]
		interface = Ti[]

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
				x = []
				x .+= 1
				[1]
				if r≠commrank
					push!(get!(sendmap, r, Ti[]), i)
				end
			end
		end

		for (k, v) ∈ sendmap
			sendmap[k]=unique(v)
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

get_params(A::AMG_data{Tv, Ti}) where {Tv, Ti} = (Tv, Ti)


function AMG!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b

	if l < AMG.n_levels
		r = AMG.levels[l].r
		Pᵀ = AMG.levels[l].Pᵀ

		smooth!(AMG, l, n_iter)
		residuals!(AMG, l)
		CSR_mul!(AMG.levels[l+1].b, Pᵀ, r)

		# Next level of AMG
		AMG.levels[l+1].x .= 0
		AMG!(AMG, l + 1, n_iter)

		correction!(AMG, l)
		smooth!(AMG, l, n_iter)
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end

function copy_portions!(result::Vector{Tv}, v::Vector{Vector{Tv}}) where {Tv}
	@assert length(result) == sum(length, v)
	pos = 1
	for subv ∈ v
		copyto!(result, pos, subv, 1, length(subv))
		pos += length(subv)
	end
	return nothing
end

"Perform computation of smoothing and residuals on more processors and call itself iteratively"
function AMG_distributed!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b

	if l < AMG.n_levels
		r = AMG.levels[l].r
		xₗ₊₁ = AMG.levels[l+1].x
		bₗ₊₁ = AMG.levels[l+1].b
		Md = AMG.levels[l].Md

		results = Vector{Vector{Tv}}(undef, nworkers())

		# compute new vector x
		# Consider using pmap! to perform distributed computation
		for _ in 1:n_iter
			@sync for (i, pid) ∈ enumerate(workers())
				@async results[i] = remotecall_fetch(smooth_distributed, pid, x, l, pid)
			end
			copy_portions!(x, results)
			x .+= Md .* b
		end

		# compute residuals
		@sync for (i, pid) ∈ enumerate(workers())
			@async results[i] = remotecall_fetch(residuals_distributed, pid, x, l, pid)
		end
		copy_portions!(r, results)
		r .= b .- r

		# compute csr
		@sync for (i, pid) ∈ enumerate(workers())
			@async results[i] = remotecall_fetch(next_b_distributed, pid, r, l, pid)
		end
		copy_portions!(bₗ₊₁, results)
		# CSR_mul!(bₗ₊₁, Pᵀ, r)

		xₗ₊₁ .= 0
		# recursive call, need to broadcast info again
		if length(xₗ₊₁) < 100_000
			AMG_threads!(AMG, l + 1, n_iter)
		else
			AMG_distributed!(AMG, l + 1, n_iter)
		end

		# compute correction
		@sync for (i, pid) ∈ enumerate(workers())
			@async results[i] = remotecall_fetch(correction_distributed, pid, xₗ₊₁, l, pid)
		end
		copy_portions!(r, results)
		x .+= r

		# smoothing operation
		for _ in 1:n_iter
			@sync for (i, pid) ∈ enumerate(workers())
				@async results[i] = remotecall_fetch(smooth_distributed, pid, x, l, pid)
			end
			copy_portions!(x, results)
			x .+= Md .* b
		end
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end

function AMG_MPI!(levels::Vector{AMG_level_MPI{Tv, Ti}}, A₀::Union{SuiteSparse.UMFPACK.UmfpackLU{Tv, Ti}, Nothing}, l::Integer, comm::MPI.Comm; n_iter = 1) where {Tv, Ti}
	comm_rank = MPI.Comm_rank(comm)
	root = 0


	if l < size(levels, 1)
		smooth_MPI!(levels, l, n_iter, comm)
		residuals_MPI!(levels, l, comm)
		# boh metti quello che vuoi tu
		CSR_mul_MPI!(levels[l+1].b, levels[l].Pᵀ, levels[l].r, comm)

		if root == comm_rank
			levels[l+1].x .= 0
		end
		AMG_MPI!(levels, A₀, l + 1, comm; n_iter)

		correction_MPI!(levels, l, comm)
		smooth_MPI!(levels, l, n_iter, comm)

	elseif root == comm_rank
		x = levels[l].x
		b = levels[l].b
		ldiv!(x, A₀, b)
	end
	return nothing
end

"Perform computation of smoothing and residuals on more processors and call itself iteratively"
function AMG_threads!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b

	if l < AMG.n_levels
		r = AMG.levels[l].r
		Pᵀ = AMG.levels[l].Pᵀ

		smooth_threads!(AMG, l, n_iter)
		residuals_threads!(AMG, l)
		CSR_mul_threads!(AMG.levels[l+1].b, Pᵀ, r)

		AMG.levels[l+1].x .= 0
		if length(AMG.levels[l+1].x) < 10_000
			AMG!(AMG, l + 1, n_iter)
		else
			AMG_threads!(AMG, l + 1, n_iter)
		end

		correction_threads!(AMG, l)
		smooth_threads!(AMG, l, n_iter)

	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end
