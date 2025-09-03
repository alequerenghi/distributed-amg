using MPI

function smooth_MPI!(AMG::AMG_data{Tv,Ti}, l, n_iter, comm::MPI.Comm) where {Tv,Ti}
    x = AMG.levels[l].x
    b = AMG.levels[l].b
    M = AMG.levels[l].M
    Md = AMG.levels[l].Md
    y = AMG.levels[l].xJacobi
    fill!(y, zero(Tv))

    @inbounds for _ ∈ 1:n_iter
        CSR_mul_MPI!(y, M, x, comm)
        x .= y .+ Md .* b
    end
    return nothing
end

function boh(colptr::Vector{Int64}, sizes::Vector{Int64})
    prefix = cumsum(sizes)
    N = length(sizes)
    out = Vector{Int64}(undef, N)
    for i ∈ 0:N-1
        lo = (i == 0 ? 0 : prefix[i]) + 1
        hi = prefix[i] + 1
        out[i+1] = colptr[hi] - colptr[lo]
    end
    return out
end


function CSR_mul_MPI!(y::Vector{Tv}, A::SparseMatrixCSC{Tv,Ti}, x::Vector{Tv}, comm::MPI.Comm) where {Tv,Ti}
    rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)
    root = 0

    MPI.Bcast!(x, comm)

    # BCAST A
    if rank == root
        M = size(A, 1)
        N = size(A, 2)
        sizes = split_count(N, comm_size)
        col_ranges = boh(A.colptr, sizes)

        # Could use findnz(A) but lets see
        colvals = Vector{Ti}(undef, length(A.rowval))
        ptr = 1
        for i in 1:N
            for _ in nzrange(A, i)
                colvals[ptr] = i
                ptr += 1
            end
        end

        col_ranges_sendbuf = UBuffer(col_ranges, 1, comm_size, Ti)
        colptrs_sendbuf = VBuffer(colvals, col_ranges)
        rowvals_sendbuf = VBuffer(A.rowval, col_ranges)
        nzvals_sendbuf = VBuffer(A.nzval, col_ranges)
    else
        col_ranges_sendbuf = UBuffer(nothing)
        colptrs_sendbuf = VBuffer(nothing)
        rowvals_sendbuf = VBuffer(nothing)
        nzvals_sendbuf = VBuffer(nothing)
    end

    M, N = MPI.Bcast((M, N), root, comm)

    # send buffer sizes
    n_elements = MPI.Scatter(col_ranges_sendbuf, Ti, comm)[1]

    # row, col and values buffers
    colptrs = Vector{Tv}(undef, n_elements)
    rowvals = Vector{Tv}(undef, n_elements)
    nzvals = Vector{Tv}(undef, n_elements)

    # send col, row and values buffers
    MPI.Scatterv!(colptrs_sendbuf, colptrs, comm)
    MPI.Scatterv!(rowvals_sendbuf, rowvals, comm)
    MPI.Scatterv!(nzvals_sendbuf, nzvals, comm)

    # reconstruct A
    A = sparse(rowvals, colptrs, nzvals)

    i_range = myrange(M, comm_size, rank + 1)
    z = zero(Tv)
    for (i_sliced, i) in zip(1:N, i_range)
        s = z
        for k in nzrange(A, i_sliced)
            j = A.rowval[k]
            v = A.nzval[k]
            s += v * x[j]
        end
        y[is] = s
    end
    MPI.Reduce!(y, +, comm)
    return nothing
end

function residuals_MPI!(AMG::AMG_data{Tv,Ti}, l, comm::MPI.Comm) where {Tv,Ti}
    A = AMG.levels[l].A
    x = AMG.levels[l].x
    b = AMG.levels[l].b
    r = AMG.levels[l].r
    fill!(r, zero(Tv))

    CSR_mul_MPI!(r, A, x, comm)
    r .= b .- r
    return nothing
end

function correction_MPI!(AMG::AMG_data{Tv,Ti}, l, comm::MPI.Comm) where {Tv,Ti}
    r = AMG.levels[l].r
    P = AMG.levels[l].P
    xₗ₊₁ = AMG.levels[l+1].x
    x = AMG.levels[l].x
    fill!(r, zero(Tv))

    CSR_mul_MPI!(r, P, xₗ₊₁, comm)
    x .+= r
    return nothing
end
