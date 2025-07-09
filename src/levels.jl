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
function AMG_initialize(A::SparseMatrixCSC{Tv, Ti}, θ, ω; interpolation_flag = 1, n_levels = 5) where {Tv, Ti}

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


NVTX.@annotate function AMG_th!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	if l < AMG.n_levels
		r = AMG.levels[l].r
		P = AMG.levels[l].P
		Pᵀ = AMG.levels[l].Pᵀ
		smooth_th!(AMG, l, n_iter)
		# display(x)
		residuals_th!(r, b, A, x) # r = b - A⋅x (residuals)
		CSR_mul_th!(AMG.levels[l+1].b, Pᵀ, r) # bₗ₊₁ = Pᵀ⋅r (restriction) 
		AMG.levels[l+1].x .= 0 # <================================================================== si
		AMG_th!(AMG, l + 1, n_iter) # then in xₗ₊₁ we have the correction at level l+1
		CSR_mul_th!(r, P, AMG.levels[l+1].x) # P⋅xₗ₊₁ (interpolation), we use r to store it
		x .+= r
		smooth_th!(AMG, l, n_iter)
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end
# MG cycle
NVTX.@annotate function AMG!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	if l < AMG.n_levels
		r = AMG.levels[l].r
		P = AMG.levels[l].P
		Pᵀ = AMG.levels[l].Pᵀ
		smooth!(AMG, l, n_iter)
		# display(x)
		residuals!(r, b, A, x) # r = b - A⋅x (residuals)
		CSR_mul!(AMG.levels[l+1].b, Pᵀ, r) # bₗ₊₁ = Pᵀ⋅r (restriction) 
		AMG.levels[l+1].x .= 0 # <================================================================== si
		AMG!(AMG, l + 1, n_iter) # then in xₗ₊₁ we have the correction at level l+1
		CSR_mul!(r, P, AMG.levels[l+1].x) # P⋅xₗ₊₁ (interpolation), we use r to store it
		x .+= r
		smooth!(AMG, l, n_iter)
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end

function AMG_om!(AMG::AMG_data{Tv, Ti}, l, n_iter, ω::Tv) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	if l < AMG.n_levels
		r = AMG.levels[l].r
		P = AMG.levels[l].P
		Pᵀ = AMG.levels[l].Pᵀ
		smooth_from_A!(AMG, l, n_iter, ω)
		residuals!(r, b, A, x) # r = b - A⋅x (residuals)
		CSR_mul!(AMG.levels[l+1].b, Pᵀ, r) # bₗ₊₁ = Pᵀ⋅r (restriction)
		AMG.levels[l+1].x .= 0 # <================================================================== si
		AMG_om!(AMG, l + 1, n_iter, ω) # then in xₗ₊₁ we have the correction at level l+1
		CSR_mul!(r, P, AMG.levels[l+1].x) # P⋅xₗ₊₁ (interpolation), we use r to store it
		x .+= r
		smooth_from_A!(AMG, l, n_iter, ω)
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end

"Perform computation of smoothing and residuals on more processors and call itself iteratively"
function AMG_distributed!(AMG::AMG_data{Tv, Ti}, l, n_iter, workers::Vector{Int}) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	n_workers = length(workers)
	futures = Vector{Future}(undef, n_workers)

	if l < AMG.n_levels
		A = AMG.levels[l].A
		r = AMG.levels[l].r
		P = AMG.levels[l].P
		Pᵀ = AMG.levels[l].Pᵀ
		M = AMG.levels[l].M
		Md = AMG.levels[l].Md
		nrows = size(AMG.levels[l].M, 2)
		xₗ₊₁ = AMG.levels[l+1].x
		bₗ₊₁ = AMG.levels[l+1].b


		# compute new vector x
		for (i, pid) ∈ enumerate(workers)
			futures[i] = @spawnat pid smooth_distributed(x, b, M, Md, n_iter, pid, n_workers)
		end
		for (i, pid) ∈ enumerate(workers)
			i1, i2 = vector_chunk_ix(nrows, n_workers, pid)
			x[i1:i2] = fetch(futures[i])
		end

		# compute residuals
		for (i, pid) ∈ enumerate(workers)
			futures[i] = @spawnat pid residuals_distributed(r, b, A, x, pid, n_workers)
		end
		for (i, pid) ∈ enumerate(workers)
			i1, i2 = vector_chunk_ix(nrows, n_workers, pid)
			r[i1:i2] = fetch(futures[i])
		end

		# compute csr
		for (i, pid) ∈ enumerate(workers)
			futures[i] = @spawnat pid CSR_mul_distributed(bₗ₊₁, Pᵀ, r, pid, n_workers)
		end
		for (i, pid) ∈ enumerate(workers)
			i1, i2 = vector_chunk_ix(size(Pᵀ, 2), n_workers, pid)
			bₗ₊₁[i1:i2] = fetch(futures[i])
		end

		xₗ₊₁ .= 0

		# recursive call, need to broadcast info again
		AMG_distributed!(AMG, l + 1, n_iter, workers)

		# compute correction
		for (i, pid) ∈ enumerate(workers)
			futures[i] = @spawnat pid correction_distributed(x, P, xₗ₊₁, pid, n_workers)
		end
		for (i, pid) ∈ enumerate(workers)
			i1, i2 = vector_chunk_ix(nrows, n_workers, pid)
			x[i1:i2] = fetch(futures[i])
		end

		# smoothing operation
		for (i, pid) ∈ enumerate(workers)
			futures[i] = @spawnat pid smooth_distributed(x, b, M, Md, n_iter, pid, n_workers)
		end
		for (i, pid) ∈ enumerate(workers)
			i1, i2 = vector_chunk_ix(nrows, n_workers, pid)
			x[i1:i2] = fetch(futures[i])
		end
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end

"Perform computation of smoothing and residuals on more processors and call itself iteratively"
function AMG_threads_v1!(AMG::AMG_data{Tv, Ti}, l, n_iter, n_threads, vfinished) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b

	if l < AMG.n_levels
		r = AMG.levels[l].r
		P = AMG.levels[l].P
		Pᵀ = AMG.levels[l].Pᵀ

		@threads for thread ∈ 1:n_threads # can be parallelized by returning a portion of vector x and then reassemble it
			smooth_threads!(AMG, l, n_iter, thread, n_threads)
		end

		@threads for thread ∈ 1:n_threads # return r to parallelize
			residuals_threads!(r, b, A, x, thread, n_threads)
		end

		@threads for thread ∈ 1:n_threads # return AMG.levels[l+1].b to parallelize
			CSR_mul_threads!(AMG.levels[l+1].b, Pᵀ, r, thread, n_threads)
		end

		AMG.levels[l+1].x .= 0

		AMG_threads_v1!(AMG, l + 1, n_iter, n_threads, vfinished) # recursive call, need to broadcast info again

		@threads for thread ∈ 1:n_threads # Can be parallelized by presenting current and previous level x
			correction_threads!(x, P, AMG.levels[l+1].x, thread, n_threads)
		end

		@threads for thread ∈ 1:n_threads
			smooth_threads!(AMG, l, n_iter, thread, n_threads)
		end

	else
		ldiv!(x, AMG.A₀, b)

	end
	return nothing
end

function AMG_threads!(AMG::AMG_data{Tv, Ti}, l, n_iter, thread, n_threads, vfinished) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	idle_work = floor(500 / l) # Boh, a caso ... thread_idle_work(x, n_threads)

	if l < AMG.n_levels
		r = AMG.levels[l].r
		P = AMG.levels[l].P
		Pᵀ = AMG.levels[l].Pᵀ

		smooth_threads!(AMG, l, n_iter, thread, n_threads)
		sync_threads!(thread, n_threads, vfinished, idle_work)

		residuals_threads!(r, b, A, x, thread, n_threads)
		sync_threads!(thread, n_threads, vfinished, idle_work)

		CSR_mul_threads!(AMG.levels[l+1].b, Pᵀ, r, thread, n_threads)
		if thread == 1
			AMG.levels[l+1].x .= 0
		end
		sync_threads!(thread, n_threads, vfinished, idle_work)

		AMG_threads!(AMG, l + 1, n_iter, thread, n_threads, vfinished)

		correction_threads!(x, P, AMG.levels[l+1].x, thread, n_threads)
		sync_threads!(thread, n_threads, vfinished, idle_work)

		smooth_threads!(AMG, l, n_iter, thread, n_threads)
		sync_threads!(thread, n_threads, vfinished, idle_work)

	else
		if thread == 1
			ldiv!(x, AMG.A₀, b)
		end
		sync_threads!(thread, n_threads, vfinished, idle_work)
	end
	return nothing
end
