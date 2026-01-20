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

	levels           = Vector{AMG_level{Tv, Ti}}(undef, 0)
	Al               = A
	l                = 1
	A₀             = 0
	coarse_condition = true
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

function dofowner!(owner::Vector{Integer}, comm::MPI.Comm)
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
	P    = MPI.Comm_size(comm)
	base = N ÷ P
	rem  = N % P

	return r < rem ? base + 1 : base
end

function build_local_to_global(N::Int, comm::MPI.Comm)
	r     = MPI.Comm_rank(comm)
	start = rank_start(r, N, comm)
	nloc  = rank_ndofs(r, N, comm)

	return collect(start:(start+nloc-1))
end

function AMG_initialize_MPI(A::Union{SparseMatrixCSC, Nothing}, θ, ω, comm::MPI.Comm; interpolation_flag = 1, n_levels = 5)::AMG_data_MPI

	root = 0
	myrank = MPI.Comm_rank(comm)

	if root == myrank
		dtypes = get_types(A)
	else
		dtypes = ()
	end

	Tv, Ti = MPI.bcast(dtypes, comm)

	θ = convert(Tv, abs(θ))
	ω = convert(Tv, abs(ω))

	levels = Vector{AMG_level_MPI{Tv, Ti}}(undef, 0)
	Al = A
	l = 1
	coarse_condition = Ref(true)
	A₀ = nothing
	while coarse_condition[]
		if root != myrank
			Al    = nothing
			Pl    = nothing
			Plᵀ = nothing
			# M = nothing
		else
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
			Plᵀ = sparse(Pl')
		end
		A    = scatterv_spm(Al, comm, Tv, Ti)
		P    = scatterv_spm(Pl, comm, Tv, Ti)
		Pᵀ = scatterv_spm(Plᵀ, comm, Tv, Ti)
		ltg  = build_local_to_global(A.m, comm)
		o    = Vector{Ti}(undef, A.n)
		dofowner!(o, comm)

		push!(levels, AMG_level_MPI(A, P, Pᵀ, ltg, o, comm))
		if root != myrank && !coarse_condition[]
			Al = speye(Tv, Ti, size(Al, 1))
			push!(levels, AMG_level_MPI(Al, Al, Al, ltg, o, comm))
		else
			NF = size(Al, 1)
			Al = Pl * Al * Plᵀ
			NC = size(Al, 1)
			#coarse_condition = NC > 200
			coarse_condition[] = l < n_levels
			if !coarse_condition[]
				Al = sparse(Al')
				Al = SparseMatrixCSC{Tv, Ti}(size(Al, 1), size(Al, 2), convert.(Ti, Al.colptr), convert.(Ti, Al.rowval), Al.nzval)
				A₀ = lu(Al)
				Al = speye(Tv, Ti, NC) # <========================================= matrice di comodo non cmq utilizzata se risolvo LU all'ultimo livello
				push!(levels, AMG_level(Al, Al, ω))
			end
			@printf("Level %2d, F/C = %7d/%d (%.1f)\n", l, NF, NC, NF / NC)
			l = l + 1
		end
		MPI.Bcast!(coarse_condition, comm)
	end
	return AMG_data(levels, A₀)
end


function scatterv_spm(A::Union{SparseMatrixCSC, Nothing}, comm::MPI.Comm, Tv::DataType, Ti::DataType)::SparseArrays.SparseMatrixCSC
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

function AMG_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, comm::MPI.Comm; n_iter = 1) where {Tv, Ti}
	myrank   = MPI.Comm_rank(comm)
	root     = 0
	commsize = MPI.Comm_size(comm)

	if l < size(amg.levels, 1)
		level = amg.levels[l]
		smooth_MPI!(level, n_iter, comm)
		residuals_MPI!(level)
		CSR_mul!(amg.levels[l+1].b, level.Pᵀ, level.r)

		amg.levels[l+1].x_local .= 0
		AMG_MPI!(amg, l + 1, comm; n_iter)

		correction_MPI!(level, amg.levels[l+1].x_local)
		smooth_MPI!(level, n_iter, comm)

	else
		if root != myrank
			MPI.Isend(amg.levels[l].b, comm)
		else
			reqs = MPI.MultiRequest(commsize)
			MPI.Gatherv!()
			x = levels[l].x
			b = levels[l].b
			ldiv!(x, A₀, b)
		end
	end
	return nothing
end

function coarse_solve!(
	amg::AMG_data_MPI{Tv, Ti},
	l::Integer,
	comm::MPI.Comm,
) where {Tv, Ti}

	myrank = MPI.Comm_rank(comm)
	root   = 0
	x      = amg.levels[l].x_local
	b      = amg.levels[l].b
	A₀   = amg.A₀
	nloc   = length(b)
	counts = MPI.Gather(nloc, comm)

	if myrank == root
		bg = Vector{Tv}(undef, sum(counts))
		xᵧ = similar(bg)
		recvbuf = VBuffer(bg, counts)
	else
		bg = nothing
		xᵧ = nothing
		recvbuf = VBuffer(nothing)
	end

	MPI.Gatherv!(b, recvbuf, comm)

	if myrank == root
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
