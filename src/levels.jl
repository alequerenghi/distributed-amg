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
	A₀ = 0
	coarse_condition = true
	while coarse_condition
		# show(stdout, "text/plain", Al)
		Pl = get_interpolant(Al, θ, interpolation_flag)
		push!(levels, AMG_level(Al, Pl, ω))
		NF = size(Al, 1)
		Al = Pl * Al * levels[l].Pᵀ
		NC = size(Al, 1)
		coarse_condition = NC > 200
		# coarse_condition = l < n_levels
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

function get_interpolant(Al::SparseMatrixCSC{Tv, Ti}, θ, interpolation_flag::Integer) where {Tv, Ti}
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
	return Pl
end

function compute_ownership(Pᵀ::SparseMatrixCSC{Tv, Ti}, owner::Vector{Int32}, comm::MPI.Comm) where {Tv, Ti}
	ownership = zeros(Ti, MPI.Comm_size(comm))
	new_owner = Vector{Int32}(undef, Pᵀ.n)
	for i ∈ 1:Pᵀ.n
		ownership .= 0
		for k ∈ nzrange(Pᵀ, i)
			j = Pᵀ.rowval[k]
			ownership[owner[j]] += 1
		end
		new_owner[i] = convert(Int32, argmax(ownership))
	end
	return new_owner
end

function setup_MPI(A::Union{Nothing, SparseMatrixCSC}, comm::MPI.Comm; θ = 0.2, ω = 0.1, interpolation_flag = 2)
	root = 0
	commsize = MPI.Comm_size(comm)
	myrank = MPI.Comm_rank(comm)

	Tv, Ti = myrank == root ? get_types(A, comm) : get_types(nothing, comm)
	levels = Vector{AMG_level_MPI{Tv, Ti}}(undef, 0)
	sizes = Vector{Ti}(undef, commsize)

	if myrank == root
		θ = convert(Tv, abs(θ))
		ω = convert(Tv, abs(ω))
		owner = Metis.partition(Metis.graph(A), commsize)
		sort_idx = sortperm(owner)
		Aₛ = A[sort_idx, sort_idx]
		acc = counter(owner)
		for i ∈ 1:commsize
			sizes[i] = get!(acc, i, zero(Ti))
		end
		Aₗ = scatterv_spm(Tv, Ti, Aₛ, sizes, comm)
	else
		Aₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
	end
	MPI.Bcast!(sizes, comm)
	coarse_condition = true
	A₀ = nothing
	while coarse_condition
		new_sizes = Vector{Ti}(undef, commsize)
		if myrank == root
			P = get_interpolant(A, θ, interpolation_flag)
			Pᵀ = sparse(P')
			new_owner = compute_ownership(Pᵀ, owner, comm)
			sort_idxₙ = sortperm(new_owner)
			Pₛ = P[sort_idxₙ, sort_idx]
			Aₙ = P * A * Pᵀ
			Aₙₛ = Aₙ[sort_idxₙ, sort_idxₙ]
			acc = counter(new_owner)
			for i ∈ 1:commsize
				new_sizes[i] = get!(acc, i, zero(Ti))
			end
			Pᵀₛ = Pᵀ[sort_idx, sort_idxₙ]
			Pₗ = scatterv_spm(Tv, Ti, Pₛ, sizes, comm)
			Aₙₗ = scatterv_spm(Tv, Ti, Aₙₛ, new_sizes, comm)
			Pᵀₗ = scatterv_spm(Tv, Ti, Pᵀₛ, new_sizes, comm)
		else
			Pₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
			Aₙₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
			Pᵀₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
		end
		MPI.Bcast!(new_sizes, comm)
		# send(new_owner)
		push!(levels, AMG_level_MPI(Aₗ, Pₗ, Pᵀₗ, sizes, new_sizes, comm))

		if myrank == root
			NF = size(A, 1)
			NC = size(Aₙ, 1)
			@printf("Level %2d, F/C = %7d/%d (%.1f)\n", length(levels), NF, NC, NF / NC)
			#coarse_condition = NC > 200
			coarse_condition = NC > 200
			if !coarse_condition
				A = A[sort_idx, sort_idx]
				A = sparse(A')
				A = SparseMatrixCSC{Tv, Ti}(size(A, 1), size(A, 2), convert.(Ti, A.colptr), convert.(Ti, A.rowval), A.nzval)
				A₀ = lu(A)
			end
			A = Aₙ
			owner = new_owner
			sort_idx = sort_idxₙ
		end
		Aₗ = Aₙₗ
		sizes = new_sizes
		coarse_condition = MPI.Bcast(coarse_condition, root, comm)
	end
	return AMG_data_MPI(levels, A₀)
	# Should probably use the sorting vector to compute residuals but not sure.
end

function scatterv_spm(::Type{Tv}, ::Type{Ti}, A::Union{Nothing, SparseMatrixCSC}, sizes::Union{Nothing, Vector}, comm::MPI.Comm) where {Tv, Ti}
	commsize = MPI.Comm_size(comm)
	myrank   = MPI.Comm_rank(comm)
	root     = 0

	dims = (myrank == root) ? [Ti(A.m), Ti(A.n)] : Vector{Ti}(undef, 2)
	MPI.Bcast!(dims, comm)
	M, N = dims

	ncols = MPI.Scatter(sizes, Ti, comm)

	if myrank == root# BCAST A
		cumulative = cumsum(sizes)
		sreqs = MPI.MultiRequest(commsize - 1)
		for i ∈ 1:(commsize-1)
			start = cumulative[i]+1
			stop = cumulative[i+1]
			# send the respective portion of the colptr vector to each rank
			MPI.Isend(A.colptr[start:(stop+1)], comm, sreqs[i]; dest = i)
		end
		# compute how many elements each rank has to receive
		n_elements = Vector{Ti}(undef, commsize)
		for i ∈ 1:commsize
			start = i>1 ? cumulative[i-1]+1 : 1
			stop = cumulative[i]
			n_elements[i] = A.colptr[stop+1] - A.colptr[start]
		end
		# I know already the size of the vector being sent to me
		# sizes_sendbuf = UBuffer(sizes, 1)
		rowval_sendbuf = VBuffer(A.rowval, n_elements)
		nzval_sendbuf = VBuffer(A.nzval, n_elements)
		MPI.Waitall(sreqs)
		colptrs = A.colptr[1:(cumulative[1]+1)]
		rowval_size = colptrs[end] - colptrs[1]
	else
		# BCAST A
		colptrs = MPI.Recv!(Vector{Ti}(undef, ncols+1), comm; source = root)
		# sizes_sendbuf = UBuffer(nothing)
		rowval_sendbuf = VBuffer(nothing)
		nzval_sendbuf = VBuffer(nothing)

		# rowval_size = MPI.Scatter(sizes_sendbuf, Ti, comm)
		rowval_size = colptrs[end] - colptrs[1]
	end
	rowvals = MPI.Scatterv!(rowval_sendbuf, Vector{Ti}(undef, rowval_size), comm)
	nzvals = MPI.Scatterv!(nzval_sendbuf, Vector{Tv}(undef, rowval_size), comm)

	colptrs .-= minimum(colptrs) - 1
	return SparseMatrixCSC{Tv, Ti}(M, length(colptrs) - 1, colptrs, rowvals, nzvals)
end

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

function AMG_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, comm::MPI.Comm; n_iter = 5) where {Tv, Ti}
	if l < size(amg.levels, 1)
		smooth_MPI!(amg, l, n_iter, comm)
		residuals_MPI!(amg, l, comm)
		restriction!(amg, l, comm)
		amg.levels[l+1].x .= 0
		AMG_MPI!(amg, l + 1, comm; n_iter)
		correction_MPI!(amg, l, comm)
		smooth_MPI!(amg, l, n_iter, comm)
	else
		coarse_solve!(amg, l, comm)
	end
	return nothing
end

function coarse_solve!(
	amg::AMG_data_MPI{Tv, Ti},
	l::Integer,
	comm::MPI.Comm,
) where {Tv, Ti}

	myrank = MPI.Comm_rank(comm)
	root = 0
	x = amg.levels[l].x
	b = amg.levels[l].b
	A₀ = amg.A₀
	nloc = length(x)
	counts = MPI.Gather(nloc, comm)

	if myrank == root
		bg = Vector{Tv}(undef, sum(counts))
		recvbuf = VBuffer(bg, counts)
	else
		recvbuf = VBuffer(nothing)
	end

	MPI.Gatherv!(b, recvbuf, comm)

	if myrank == root
		xᵧ = similar(bg)
		ldiv!(xᵧ, A₀, bg)
		sendbuf = VBuffer(xᵧ, counts)
	else
		sendbuf = VBuffer(nothing)
	end

	MPI.Scatterv!(sendbuf, x, comm)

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
