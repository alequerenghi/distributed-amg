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



function AMG_initialize_MPI(A::Union{SparseMatrixCSC, Nothing}, θ, ω, comm::MPI.Comm; interpolation_flag = 1, n_levels = 5)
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
	coarse_condition = true
	A₀ = nothing
	while coarse_condition
		if root != myrank
			Al    = nothing
			Pl    = nothing
			Plᵀ = nothing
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
		Ao   = scatterv_spm(Al, comm, Tv, Ti)
		P    = scatterv_spm(Pl, comm, Tv, Ti)
		Pᵀ = scatterv_spm(Plᵀ, comm, Tv, Ti)
		push!(levels, AMG_level_MPI(Ao, P, Pᵀ, comm))
		if root == myrank
			NF = size(Al, 1)
			Al = Pl * Al * Plᵀ
			NC = size(Al, 1)
			#coarse_condition = NC > 200
			coarse_condition = l <= n_levels
			if l == n_levels
				Al = sparse(Al')
				Al = SparseMatrixCSC{Tv, Ti}(size(Al, 1), size(Al, 2), convert.(Ti, Al.colptr), convert.(Ti, Al.rowval), Al.nzval)
				A₀ = lu(Al)
			end
			@printf("Level %2d, F/C = %7d/%d (%.1f)\n", l, NF, NC, NF / NC)
		end
		coarse_condition = MPI.Bcast(coarse_condition, root, comm)
		l = l + 1
	end
	return AMG_data_MPI(levels, A₀)
end


function scatterv_spm(A::Union{SparseMatrixCSC, Nothing}, comm::MPI.Comm, Tv::DataType, Ti::DataType)
	comm_rank = MPI.Comm_rank(comm)
	comm_size = MPI.Comm_size(comm)
	root = 0

	if root == comm_rank
		lengths = [A.m, A.n]
	else
		lengths = Vector{Ti}(undef, 2)
	end

	MPI.Bcast!(lengths, comm)
	M, N = lengths

	# BCAST A
	if comm_rank == root
		sreqs = MPI.MultiRequest(comm_size - 1)
		for i ∈ 1:(comm_size-1)
			send_range = myrange(N, comm_size, i + 1)
			start, stop = send_range.start, send_range.stop
			MPI.Isend(A.colptr[start:(stop+1)], comm, sreqs[i]; dest = i)
		end
		MPI.Waitall(sreqs)
		vals_sizes = compute_col_ranges(A.colptr, comm_size)
		sizes_sendbuf = UBuffer(vals_sizes, 1)
		rowval_sendbuf = VBuffer(A.rowval, vals_sizes)
		nzval_sendbuf = VBuffer(A.nzval, vals_sizes)
		q, r = divrem(N, comm_size)
		colptrs = A.colptr[1:(r==0 ? q+1 : q+2)]
	else
		colptrs = MPI.Recv!(Vector{Ti}(undef, length(myrange(N, comm_size, comm_rank + 1)) + 1), comm; source = root)
		sizes_sendbuf = UBuffer(nothing)
		rowval_sendbuf = VBuffer(nothing)
		nzval_sendbuf = VBuffer(nothing)
	end
	rowval_size = MPI.Scatter(sizes_sendbuf, Ti, comm)
	rowvals = MPI.Scatterv!(rowval_sendbuf, Vector{Ti}(undef, rowval_size), comm)
	nzvals = MPI.Scatterv!(nzval_sendbuf, Vector{Tv}(undef, rowval_size), comm)

	colptrs .-= minimum(colptrs) - 1
	return SparseMatrixCSC{Tv, Ti}(M, length(colptrs) - 1, colptrs, rowvals, nzvals)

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

function AMG_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, comm::MPI.Comm; n_iter = 1) where {Tv, Ti}
	myrank = MPI.Comm_rank(comm)
	root = 0
	commsize = MPI.Comm_size(comm)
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

# function norm!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
# 	x = amg.levels[l].x
# 	g = amg.levels[l].x_ghosts
# 	r = similar(x)
# 	b = amg.levels[l].b
# 	A = amg.levels[l].A
# 	myrank = MPI.Comm_rank(comm)
# 	haloexchange!(x, g, amg.levels[l].layout, l, comm)
# 	CSR_mul_MPI!(r, A, x, g, amg.levels[l].layout, comm)
# 	r .-= b
# 	r0 = sum(abs2, r)
# 	r1 = MPI.Allreduce(r0, MPI.SUM, comm)
# 	return sqrt(r1)
# end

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
