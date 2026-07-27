function smoother_op(A::SparseMatrixCSC{Tv, Ti}, ω::Tv) where {Tv, Ti}
    M = SparseMatrixCSC{Tv, Ti}(A.m, A.n, A.colptr, A.rowval, copy(A.nzval))
    Md = Vector{Tv}(undef, A.n)
    u = one(Tv)
    for i ∈ 1:size(A, 2)
        aᵢᵢ = u
        for k ∈ nzrange(A, i)
            j = A.rowval[k]
            if i == j
                aᵢᵢ = A.nzval[k]
                M.nzval[k] = u - ω
            end
        end
        for k ∈ nzrange(A, i)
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
function AMG_initialize(A::SparseMatrixCSC{Tv, Ti}, θ, ω; interpolation_flag = 2, n_levels = 5)::AMG_data{Tv, Ti} where {Tv, Ti}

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
		coarse_condition = NC > 2000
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

function get_interpolant(Al::SparseMatrixCSC{Tv, Ti}, θ, interpolation_flag) where {Tv, Ti}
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
	ownerₙ = Vector{Int32}(undef, Pᵀ.n)
	for i ∈ 1:Pᵀ.n
		ownership .= 0
		for k ∈ nzrange(Pᵀ, i)
			j = Pᵀ.rowval[k]
			ownership[owner[j]] += 1
		end
		ownerₙ[i] = convert(Int32, argmax(ownership))
	end
	return ownerₙ
end

function setup_MPI(A::Union{Nothing, SparseMatrixCSC}, comm::MPI.Comm; θ = 0.2, ω = 1.0, interpolation_flag = 2)
	root = 0
	commsize = MPI.Comm_size(comm)
	myrank = MPI.Comm_rank(comm)

	Tv, Ti = myrank == root ? get_types(A, comm) : get_types(nothing, comm)
	levels = Vector{AMG_level_MPI{Tv, Ti}}(undef, 0)
	sizes = Vector{Ti}(undef, commsize)

	if myrank == root
		θ = convert(Tv, abs(θ))
		ω = convert(Tv, abs(ω))
		owner = Metis.partition(Metis.graph(A, check_hermitian=false), commsize)
		sort_idx = sortperm(owner)
		sort_idxₑ = sort_idx
		owner = owner[sort_idx]
		A = A[sort_idx, sort_idx]
		acc = counter(owner)
		for i ∈ 1:commsize
			sizes[i] = get!(acc, i, zero(Ti))
		end
		M, Md = smoother_op(A, ω)
		Aₗ = scatterv_spm(Tv, Ti, A, sizes, comm)
		Mₗ = scatterv_spm(Tv, Ti, M, sizes, comm)
		sendbuf = VBuffer(Md, sizes)
	else
		Aₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
		Mₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
		sendbuf = VBuffer(nothing)
	end
	MPI.Bcast!(sizes, comm)
	perm, Nₒ = interior_permutation(Aₗ, sizes, comm)
	permₑ = perm
	Mdₗ = MPI.Scatterv!(sendbuf, Vector{Tv}(undef, sizes[myrank+1]), comm)
	coarse_condition = true
	A₀ = nothing
	sizesₙ = Vector{Ti}(undef, commsize)
	while coarse_condition
		if myrank == root
			P = get_interpolant(A, θ, interpolation_flag)
			Pᵀ = sparse(P')
			Aₙ = P * A * Pᵀ
			ownerₙ = compute_ownership(Pᵀ, owner, comm) #Metis.partition(Metis.graph(Aₙ, check_hermitian=false), commsize) #
			sort_idxₙ = sortperm(ownerₙ)
			ownerₙ = ownerₙ[sort_idxₙ]
			P = P[sort_idxₙ, :]
			Pᵀ = Pᵀ[:, sort_idxₙ]
			Aₙ = Aₙ[sort_idxₙ, sort_idxₙ]
			acc = counter(ownerₙ)
			for i ∈ 1:commsize
				sizesₙ[i] = get!(acc, i, zero(Ti))
			end
			Pₗ = scatterv_spm(Tv, Ti, P, sizes, comm)
			Pᵀₗ = scatterv_spm(Tv, Ti, Pᵀ, sizesₙ, comm)
			Aₙₗ = scatterv_spm(Tv, Ti, Aₙ, sizesₙ, comm)
		else
			Pₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
			Pᵀₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
			Aₙₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
		end
		MPI.Bcast!(sizesₙ, comm)
		permₙ, N_interiorₙ = interior_permutation(Aₙₗ, sizesₙ, comm)
		push!(levels, AMG_level_MPI(Aₗ, Pₗ, Pᵀₗ, Mₗ, Mdₗ, sizes, sizesₙ, perm, permₙ, Nₒ, comm))

		if myrank == root
			NF = size(A, 1)
			NC = size(Aₙ, 1)
			@printf("Level %2d, F/C = %7d/%d (%.1f)\n", length(levels), NF, NC, NF / NC)
			coarse_condition = NC > 2000
 
		end
		coarse_condition = MPI.Bcast(coarse_condition, root, comm)
		if !coarse_condition
			if myrank == root
				perm_g = MPI.Gatherv!(perm, VBuffer(Vector{Ti}(undef, size(A, 2)), sizes), comm)
				A = A[perm_g, perm_g]
				A = sparse(A')
				A = SparseMatrixCSC{Tv, Ti}(size(A, 1), size(A, 2), convert.(Ti, A.colptr), convert.(Ti, A.rowval), A.nzval)
				A₀ = lu(A)
			else
				perm .+= sum(sizes[1:(myrank)])
				MPI.Gatherv!(perm, nothing, comm)
			end
		else
			if myrank == root
				A = Aₙ
				owner = ownerₙ
				sort_idx = sort_idxₙ
				Mₙ, Mdₙ = smoother_op(Aₙ, ω)
				Mₗ = scatterv_spm(Tv, Ti, Mₙ, sizesₙ, comm)
				sendbuf = VBuffer(Mdₙ, sizesₙ)
			else
				Mₗ = scatterv_spm(Tv, Ti, nothing, nothing, comm)
			end
			Mdₗ = MPI.Scatterv!(sendbuf, Vector{Tv}(undef, sizesₙ[myrank+1]), comm)
			Aₗ = Aₙₗ
			sizes .= sizesₙ
			Nₒ = N_interiorₙ
			perm = permₙ
		end
	end
	return myrank == root ? AMG_data_MPI(levels, A₀, sort_idxₑ, permₑ) : AMG_data_MPI(levels, A₀, nothing, permₑ)
	# Should probably use the sorting vector to compute residuals but not sure.
end

function scatterv_spm(::Type{Tv}, ::Type{Ti}, A::Union{Nothing, SparseMatrixCSC}, sizes::Union{Nothing, Vector}, comm::MPI.Comm) where {Tv, Ti}
	commsize = MPI.Comm_size(comm)
	myrank   = MPI.Comm_rank(comm)
	root     = 0

	M = (myrank == root) ? Ti(A.m) : zero(Ti)
	M = MPI.Bcast(M, root, comm)

	ncols = MPI.Scatter(sizes, Ti, comm)

	if myrank == root
		cs = cumsum(sizes)
		sreqs = MPI.MultiRequest(commsize - 1)
		for i ∈ 1:(commsize-1)
			startᵢ = cs[i]+1
			stopᵢ  = cs[i+1]
			# send the respective portion of the colptr vector to each rank
			MPI.Isend(@view(A.colptr[startᵢ:(stopᵢ+1)]), comm, sreqs[i]; dest = i)
		end
		# compute how many elements each rank has to receive
		n_elements = Vector{Ti}(undef, commsize)
		for i ∈ 1:commsize
			startᵢ = i>1 ? cs[i-1]+1 : 1
			stopᵢ = cs[i]
			n_elements[i] = A.colptr[stopᵢ+1] - A.colptr[startᵢ]
		end
		# I know already the size of the vector being sent to me
		# sizes_sendbuf = UBuffer(sizes, 1)
		rowval_sendbuf = VBuffer(A.rowval, n_elements)
		nzval_sendbuf  = VBuffer(A.nzval, n_elements)
		colptr         = A.colptr[1:(cs[1]+1)]
		rowval_size    = colptr[end] - colptr[1]
		MPI.Waitall(sreqs)
	else
		colptr         = MPI.Recv!(Vector{Ti}(undef, ncols+1), comm; source = root)
		rowval_sendbuf = VBuffer(nothing)
		nzval_sendbuf  = VBuffer(nothing)
		rowval_size    = colptr[end] - colptr[1]
	end
	rowval = MPI.Scatterv!(rowval_sendbuf, Vector{Ti}(undef, rowval_size), comm)
	nzval  = MPI.Scatterv!(nzval_sendbuf, Vector{Tv}(undef, rowval_size), comm)
	colptr .-= minimum(colptr) - 1
	return SparseMatrixCSC{Tv, Ti}(M, length(colptr) - 1, colptr, rowval, nzval)
end

function interior_permutation(M::SparseMatrixCSC{Tv, Ti}, sizes::Vector{Ti}, comm::MPI.Comm) where {Tv, Ti}
	myrank = MPI.Comm_rank(comm)

	startᵢ = (myrank > 0) ? sum(@view sizes[1:myrank])+1 : 1
	stopᵢ  = startᵢ + sizes[myrank+1] - 1

	n = size(M, 2)
	isinterface = falses(n)

	@inbounds for i ∈ 1:n
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			if j < startᵢ || j > stopᵢ
				isinterface[i] = true
				break
			end
		end
	end
	N_interior = n - count(isinterface)
	iₗ       = 1
	iₒ       = N_interior + 1
	perm       = Vector{Ti}(undef, n)
	@inbounds for i ∈ 1:n
		if isinterface[i]
			perm[iₒ] = i
			iₒ += 1
		else
			perm[iₗ] = i
			iₗ += 1
		end
	end
	return perm, convert(Ti, N_interior)
end

function scatter_amg_MPI(amg::Union{Nothing, AMG_data}, comm::MPI.Comm) 
    commsize  = MPI.Comm_size(comm)
    myrank  = MPI.Comm_rank(comm)
    root    = 0

    n_levels  = root == myrank ? length(amg.levels) : 0
    n_levels  = MPI.Bcast(n_levels, root, comm)
    Tv, Ti = myrank == root ? get_types(amg.levels[1].A, comm) : get_types(nothing, comm)
    levels = Vector{AMG_level_MPI{Tv, Ti}}(undef, n_levels)
    sizes     = Vector{Ti}(undef, commsize)
    sizesₙ    = Vector{Ti}(undef, commsize)
    A₀        = nothing
    permₑ     = nothing

    if root == myrank
        lvl         = amg.levels[1]
        owner       = Metis.partition(Metis.graph(lvl.A, check_hermitian=false), commsize)
        sort_idx    = sortperm(owner)
        sort_idxₑ   = sort_idx
        owner       = owner[sort_idx]
        lvl.A      .= lvl.A[sort_idx, sort_idx]
        lvl.M      .= lvl.M[sort_idx, sort_idx]
        lvl.Md     .= lvl.Md[sort_idx]
        acc = counter(owner)
        for i ∈ 1:commsize
            sizes[i] = get!(acc, i, zero(Ti))
        end
        Aₗ       = scatterv_spm(Tv, Ti, lvl.A, sizes, comm)
        Mₗ       = scatterv_spm(Tv, Ti, lvl.M, sizes, comm)
        sendbuf  = VBuffer(lvl.Md, sizes)
    else
        Aₗ  = scatterv_spm(Tv, Ti, nothing, nothing, comm)
        Mₗ  = scatterv_spm(Tv, Ti, nothing, nothing, comm)
        sendbuf = VBuffer(nothing)
    end
    MPI.Bcast!(sizes, comm)
    perm, Nₒ  = interior_permutation(Aₗ, sizes, comm)
    permₑ     = perm
    Mdₗ       = MPI.Scatterv!(sendbuf, Vector{Tv}(undef, sizes[myrank+1]),
                              comm)
    for l ∈ 1:n_levels
        if root == myrank
            lvl       = amg.levels[l]
            lvlₙ      = n_levels > l ? amg.levels[l+1] : amg.levels[1]
            ownerₙ    = compute_ownership(lvl.Pᵀ, owner, comm)
            sort_idxₙ = sortperm(ownerₙ)
            ownerₙ    = ownerₙ[sort_idxₙ]
            if n_levels == l
                Aₙ  = lvl.P * lvl.A * lvl.Pᵀ
                Aₙ .= Aₙ[sort_idxₙ, sort_idxₙ]
            else
                lvlₙ.A   .= lvlₙ.A[sort_idxₙ, sort_idxₙ]
                show(stdout, "text/plain", lvlₙ.A)
            end
            lvl.P    .= lvl.P[sort_idxₙ, sort_idx]
            lvl.Pᵀ   .= lvl.Pᵀ[sort_idx, sort_idxₙ]
            acc       = counter(ownerₙ)
            for i ∈ 1:commsize
                sizesₙ[i] = get!(acc, i, zero(Ti))
            end
            Pₗ        = scatterv_spm(Tv, Ti, lvl.P, sizes, comm)
            Pᵀₗ       = scatterv_spm(Tv, Ti, lvl.Pᵀ, sizesₙ, comm)
            Aₙₗ       = scatterv_spm(Tv, Ti, n_levels == l ? Aₙ : lvlₙ.A,
                                     sizesₙ, comm)
        else
            Pₗ        = scatterv_spm(Tv, Ti, nothing, nothing, comm)
            Pᵀₗ       = scatterv_spm(Tv, Ti, nothing, nothing, comm)
            Aₙₗ       = scatterv_spm(Tv, Ti, nothing, nothing, comm)
        end
        MPI.Bcast!(sizesₙ, comm)
        permₙ, Nₒₙ  = interior_permutation(Aₙₗ, sizesₙ, comm)
        levels[l]   = AMG_level_MPI(Aₗ, Pₗ, Pᵀₗ, Mₗ, Mdₗ, sizes, sizesₙ, perm, permₙ, Nₒ, comm)
        if n_levels > l
            if myrank == root
                owner     = ownerₙ
                sort_idx  = sort_idxₙ
                lvlₙ.M   .= lvlₙ.M[sort_idx, sort_idx]
                Mₗ        = scatterv_spm(Tv, Ti, lvlₙ.M, sizesₙ, comm)
                sendbuf   = VBuffer(lvlₙ.Md, sizesₙ)
            else
                Mₗ        = scatterv_spm(Tv, Ti, nothing, nothing, comm)
            end
            Mdₗ     = MPI.Scatterv!(sendbuf, Vector{Tv}(undef, sizesₙ[myrank+1]), comm)
            Aₗ      = Aₙₗ
            sizes  .= sizesₙ
            Nₒ      = Nₒₙ
            perm    = permₙ
        else
            if myrank == root
                perm_g  = MPI.Gatherv!(perm, VBuffer(Vector{Ti}(undef,
                                                                size(lvl.A,
                                                                     2)),
                                                                     sizes),
                                                                     comm)
                lvl.A  .= lvl.A[perm_g, perm_g]
                lvl.A  .= sparse(lvl.A')
                lvl.A  .= SparseMatrixCSC{Tv, Ti}(size(lvl.A, 1), size(lvl.A, 2),
                                                  convert.(Ti, lvl.A.colptr),
                                                  convert.(Ti, lvl.A.rowval),
                                                  lvl.A.nzval)
                A₀      = lu(lvl.A)
            else
                perm  .+= sum(sizes[1:(myrank)])
                MPI.Gatherv!(perm, nothing, comm)
            end
        end
    end
    return AMG_data_MPI(levels, A₀, root == myrank ? sort_idxₑ : nothing, permₑ)
end

function inject_solution!(amg::AMG_data_MPI{Tv, Ti}, b::Union{Vector{Tv}, Nothing}, comm::MPI.Comm) where {Tv, Ti}
    myrank = MPI.Comm_rank(comm)
    b .= b[amg.sort_vec]

    sizes = MPI.Gather(length(amg.levels[1].b), comm)
    b_loc = Vector{Tv}(undef, length(amg.levels[1].b))
    if myrank == 0
        MPI.Scatterv!(VBuffer(b, sizes), b_loc, comm)
    else
        MPI.Scatterv!(nothing, b_loc, comm)
    end
    amg.levels[1].b .= b_loc[amg.perm]
    return nothing
end

function export_solution!(amg::AMG_data_MPI{Tv, Ti}, x::Union{Vector{Tv}, Nothing}, comm) where {Tv, Ti}

	myrank = MPI.Comm_rank(comm)
	sizes = MPI.Gather(length(amg.levels[1].x), comm)
	inv_perm = invperm(amg.perm)
	xₑ = amg.levels[1].x[inv_perm]
	if 0 == myrank
		MPI.Gatherv!(xₑ, VBuffer(x, sizes), comm)
	else
		MPI.Gatherv!(xₑ, nothing, comm)
	end
  x .= x[invperm(amg.sort_vec)]
	return nothing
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
	root   = 0
	x      = amg.levels[l].x
	b      = amg.levels[l].b
	counts = MPI.Gather(length(x), comm)
	if myrank == root
		MPI.Gatherv!(b, VBuffer(amg.b, counts), comm)
		ldiv!(amg.x, amg.A₀, amg.b)
		sendbuf = VBuffer(amg.x, counts)
	else
		MPI.Gatherv!(b, nothing, comm)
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
