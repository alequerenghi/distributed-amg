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
		# Consider using pmap! to perform distributed computation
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
function AMG_threads!(AMG::AMG_data{Tv, Ti}, l, n_iter, n_threads) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b

	if l < AMG.n_levels
		r = AMG.levels[l].r
		Pᵀ = AMG.levels[l].Pᵀ
		y = AMG.levels[l].xJacobi

		# fix this method: write into xJacobi and then copy at the end
		# can be parallelized by returning a portion of vector x and then reassemble it
		for _ ∈ 1:n_iter
			@threads for thread ∈ 1:n_threads
				smooth_threads!(AMG, l, thread, n_threads)
			end
			x .= y
		end
		residuals_threads!(AMG, l, n_threads)
		CSR_mul_threads!(AMG.levels[l+1].b, Pᵀ, r, n_threads)

		AMG.levels[l+1].x .= 0
		if length(AMG.levels[l+1].x) < 50_000
			AMG!(AMG, l+1, n_iter)
		else
			AMG_threads!(AMG, l + 1, n_iter, n_threads)
		end

		correction_threads!(AMG, l, n_threads)
		# qui esplode dopo la 5 iterazione
		for _ ∈ 1:n_iter
			@threads for thread ∈ 1:n_threads
				smooth_threads!(AMG, l, thread, n_threads)
			end
			x .= y
		end
	else
		ldiv!(x, AMG.A₀, b)
	end
	return nothing
end
