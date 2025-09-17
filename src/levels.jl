function smoother_op(A::SparseMatrixCSC{Tv,Ti}, ω::Tv) where {Tv,Ti}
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
speye(::Type{Tv}, ::Type{Ti}, n) where {Tv,Ti} = sparse(convert.(Ti, 1:n), convert.(Ti, 1:n), ones(Tv, n))

"Solve first iteration cycle of AMG"
function AMG_initialize(A::SparseMatrixCSC{Tv,Ti}, θ, ω; interpolation_flag=1, n_levels=5)::AMG_data{Tv,Ti} where {Tv,Ti}

    θ = convert(Tv, abs(θ))
    ω = convert(Tv, abs(ω))

    levels = Vector{AMG_level{Tv,Ti}}(undef, 0)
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
            Al = SparseMatrixCSC{Tv,Ti}(size(Al, 1), size(Al, 2), convert.(Ti, Al.colptr), convert.(Ti, Al.rowval), Al.nzval)
            A₀ = lu(Al)
            Al = speye(Tv, Ti, NC) # <========================================= matrice di comodo non cmq utilizzata se risolvo LU all'ultimo livello
            push!(levels, AMG_level(Al, Al, ω))
        end
        @printf("Level %2d, F/C = %7d/%d (%.1f)\n", l, NF, NC, NF / NC)
        l = l + 1
    end
    return AMG_data(levels, A₀)
end


function AMG!(AMG::AMG_data{Tv,Ti}, l, n_iter) where {Tv,Ti}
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
function AMG_distributed!(AMG::AMG_data{Tv,Ti}, l, n_iter) where {Tv,Ti}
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

function AMG_MPI!(AMG, l, comm::MPI.Comm; n_iter=1)
    comm_rank = MPI.Comm_rank(comm)
    root = 0

    if comm_rank == root
        cond = l < AMG.n_levels
    else
        cond = false
    end

    cond = MPI.Bcast(cond, root, comm)

    if cond
        if comm_rank == root
            m = length(AMG.levels[l].x)
            mₗ₊₁ = length(AMG.levels[l+1].x)
            A = AMG.levels[l].A
        else
            m = 0
            mₗ₊₁ = 0
            A = nothing
        end

        precomputed = precompute_colval_rowval(A, comm)

        m = MPI.Bcast(m, root, comm)
        mₗ₊₁ = MPI.Bcast(mₗ₊₁, root, comm)

        smooth_MPI!(AMG, l, n_iter, comm, m, precomputed...)
        residuals_MPI!(AMG, l, comm, m, precomputed...)
        prepare_next!(AMG, l, comm, m, mₗ₊₁)

        AMG_MPI!(AMG, l + 1, comm; n_iter)

        correction_MPI!(AMG, l, comm, m, mₗ₊₁)
        smooth_MPI!(AMG, l, n_iter, comm, m, precomputed...)

    elseif comm_rank == root
        x = AMG.levels[l].x
        b = AMG.levels[l].b
        ldiv!(x, AMG.A₀, b)
    end
    return nothing
end

"Perform computation of smoothing and residuals on more processors and call itself iteratively"
function AMG_threads!(AMG::AMG_data{Tv,Ti}, l, n_iter) where {Tv,Ti}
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