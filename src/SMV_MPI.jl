using MPI, SparseArrays

function smooth_MPI!(AMG, l::Int, n_iter::Int, comm::MPI.Comm, m::Integer, rowvals::Vector{<:Integer}, colvals::Vector{<:Integer}, size_receiving::Integer)
    comm_rank = MPI.Comm_rank(comm)
    root = 0
    if comm_rank == root
        x = AMG.levels[l].x
        b = AMG.levels[l].b
        M = AMG.levels[l].M
        Md = AMG.levels[l].Md
        y = AMG.levels[l].xJacobi
    else
        x = Vector{Float64}(undef, m)
        y = zeros(m)
        M = nothing
    end

    @inbounds for _ ∈ 1:n_iter
        CSR_mul_MPI!(y, M, x, comm, rowvals, colvals, size_receiving)
        if comm_rank == root
            x .= y .+ Md .* b
        end
    end
    return nothing
end

function precompute_colval_rowval(A, comm::MPI.Comm)::Tuple{Vector{Integer},Vector{Integer},Integer}
    comm_rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)
    root = 0

    # SCATTER A.rowval and A.colval
    if comm_rank == root
        N = size(A, 2)
        chunk_sizes = compute_column_chunk(N, comm_size)
        col_ranges = compute_col_ranges(A.colptr, chunk_sizes)

        colvals = Vector{Int64}(undef, length(A.rowval))
        expand_colptr!(colvals, A)

        col_ranges_sendbuf = UBuffer(col_ranges, 1)
        colvals_sendbuf = VBuffer(colvals, col_ranges)
        rowvals_sendbuf = VBuffer(A.rowval, col_ranges)
        # nzvals_sendbuf = VBuffer(A.nzval, col_ranges)
    else
        N = 0
        col_ranges_sendbuf = UBuffer(nothing)
        colvals_sendbuf = VBuffer(nothing)
        rowvals_sendbuf = VBuffer(nothing)
        # nzvals_sendbuf = VBuffer(nothing)
    end

    N = MPI.Bcast(N, root, comm)

    # send buffer sizes
    size_receiving = MPI.Scatter(col_ranges_sendbuf, Int64, comm)[1]

    # row, col and values buffers
    colvals = Vector{Int64}(undef, size_receiving)
    rowvals = Vector{Int64}(undef, size_receiving)
    # nzvals = Vector{Tv}(undef, size_receiving)

    # send col, row and values buffers
    MPI.Scatterv!(colvals_sendbuf, colvals, comm)
    MPI.Scatterv!(rowvals_sendbuf, rowvals, comm)
    # MPI.Scatterv!(nzvals_sendbuf, nzvals, comm)

    return (rowvals, colvals, size_receiving)
end

function CSR_mul_MPI!(y::Vector{Tv}, A, x::Vector{Tv}, comm::MPI.Comm, rowvals::Vector{<:Integer}, colvals::Vector{<:Integer}, size_receiving::Integer) where {Tv}
    comm_rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)
    root = 0

    MPI.Bcast!(x, comm)

    if comm_rank == root
        N = size(A, 2)
        chunk_sizes = compute_column_chunk(N, comm_size)
        col_ranges = compute_col_ranges(A.colptr, chunk_sizes)
        nzvals_sendbuf = VBuffer(A.nzval, col_ranges)
    else
        nzvals_sendbuf = VBuffer(nothing)
    end
    nzvals = Vector{Tv}(undef, size_receiving)

    MPI.Scatterv!(nzvals_sendbuf, nzvals, comm)

    # reconstruct A
    A = sparse(rowvals, colvals, nzvals)

    i_range = myrange(length(x), comm_size, comm_rank + 1)
    z = zero(Tv)
    for i in i_range
        s = z
        for k in nzrange(A, i)
            j = A.rowval[k]
            v = A.nzval[k]
            s += v * x[j]
        end
        y[i] = s
    end
    MPI.Reduce!(y, +, comm)
    return nothing
end


function CSR_mul_MPI!(y::Vector{Tv}, A, x::Vector{Tv}, comm::MPI.Comm) where {Tv}
    comm_rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)
    root = 0

    MPI.Bcast!(x, comm)

    # BCAST A
    if comm_rank == root
        N = size(A, 2)
        chunk_sizes = compute_column_chunk(N, comm_size)
        col_ranges = compute_col_ranges(A.colptr, chunk_sizes)

        # Could use findnz(A) but lets see
        colvals = Vector{Int64}(undef, length(A.rowval))
        expand_colptr!(colvals, A)

        col_ranges_sendbuf = UBuffer(col_ranges, 1)
        colvals_sendbuf = VBuffer(colvals, col_ranges)
        rowvals_sendbuf = VBuffer(A.rowval, col_ranges)
        nzvals_sendbuf = VBuffer(A.nzval, col_ranges)
    else
        N = 0
        col_ranges_sendbuf = UBuffer(nothing)
        colvals_sendbuf = VBuffer(nothing)
        rowvals_sendbuf = VBuffer(nothing)
        nzvals_sendbuf = VBuffer(nothing)
    end

    N = MPI.Bcast(N, root, comm)

    # send buffer sizes
    size_receiving = MPI.Scatter(col_ranges_sendbuf, Int64, comm)[1]

    # row, col and values buffers
    colvals = Vector{Int64}(undef, size_receiving)
    rowvals = Vector{Int64}(undef, size_receiving)
    nzvals = Vector{Tv}(undef, size_receiving)

    # send col, row and values buffers
    MPI.Scatterv!(colvals_sendbuf, colvals, comm)
    MPI.Scatterv!(rowvals_sendbuf, rowvals, comm)
    MPI.Scatterv!(nzvals_sendbuf, nzvals, comm)

    # reconstruct A
    A = sparse(rowvals, colvals, nzvals)

    i_range = myrange(N, comm_size, comm_rank + 1)
    z = zero(Tv)
    for i in i_range
        s = z
        for k in nzrange(A, i)
            j = A.rowval[k]
            v = A.nzval[k]
            s += v * x[j]
        end
        y[i] = s
    end
    MPI.Reduce!(y, +, comm)
    return nothing
end

function residuals_MPI!(AMG, l::Int, comm::MPI.Comm, M::Int, rowvals::Vector{<:Integer}, colvals::Vector{<:Integer}, size_receiving::Integer)
    comm_rank = MPI.Comm_rank(comm)
    root = 0

    if comm_rank == root
        A = AMG.levels[l].A
        x = AMG.levels[l].x
        b = AMG.levels[l].b
        r = AMG.levels[l].r
    else
        A = nothing
        x = Vector{Float64}(undef, M)
        r = zeros(M)
    end

    CSR_mul_MPI!(r, A, x, comm, rowvals, colvals, size_receiving)
    if comm_rank == root
        r .= b .- r
    end
    return nothing
end

function correction_MPI!(AMG, l::Int, comm::MPI.Comm, M::Int, Mₗ₊₁::Int)
    comm_rank = MPI.Comm_rank(comm)
    root = 0

    if comm_rank == root
        r = AMG.levels[l].r
        P = AMG.levels[l].P
        xₗ₊₁ = AMG.levels[l+1].x
        x = AMG.levels[l].x
    else
        P = nothing
        xₗ₊₁ = Vector{Float64}(undef, Mₗ₊₁)
        r = zeros(M)
    end

    CSR_mul_MPI!(r, P, xₗ₊₁, comm)
    if comm_rank == root
        x .+= r
    end
    return nothing
end

function prepare_next!(AMG, l::Int, comm::MPI.Comm, m::Int, mₗ₊₁::Int)
    comm_rank = MPI.Comm_rank(comm)
    root = 0

    if comm_rank == root
        r = AMG.levels[l].r
        bₗ₊₁ = AMG.levels[l+1].b
        Pᵀ = AMG.levels[l].Pᵀ
        xₗ₊₁ = AMG.levels[l+1].x
    else
        r = Vector{Float64}(undef, m)
        Pᵀ = nothing
        bₗ₊₁ = zeros(mₗ₊₁)
    end

    if comm_rank == root
        bₗ₊₁ .= 0
    end

    CSR_mul_MPI!(bₗ₊₁, Pᵀ, r, comm)

    if comm_rank == root
        xₗ₊₁ .= 0
    end

    return nothing
end