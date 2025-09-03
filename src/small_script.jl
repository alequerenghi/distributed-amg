using SparseArrays, LinearAlgebra, MPI

function split_count(N, n)
    q, r = divrem(N, n)
    [i <= r ? q + 1 : q for i in 1:n]
end

function boh(colptr::Vector{Int64}, sizes::Vector{Int64})
    prefix = cumsum(sizes)
    N = length(sizes)
    out = Vector{Int64}(undef, N)
    for i ∈ 0:N-1
        lo = (i == 0 ? 0 : prefix[i]) + 1
        hi = prefix[i+1] + 1
        out[i+1] = colptr[hi] - colptr[lo]
    end
    return out
end

function myrange(N, nchunks, pid)::UnitRange{Int}
    q, r = divrem(N, nchunks)
    if pid <= r
        first = (q + 1) * (pid - 1) + 1
        last = first + q
    else
        first = (q + 1) * (r) + q * (pid - 1 - r) + 1
        last = first + q - 1
    end
    return first:last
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

        col_ranges_sendbuf = UBuffer(col_ranges, 1)
        colptrs_sendbuf = VBuffer(colvals, col_ranges)
        rowvals_sendbuf = VBuffer(A.rowval, col_ranges)
        nzvals_sendbuf = VBuffer(A.nzval, col_ranges)
    else
        M = 0
        N = 0
        col_ranges_sendbuf = UBuffer(nothing)
        colptrs_sendbuf = VBuffer(nothing)
        rowvals_sendbuf = VBuffer(nothing)
        nzvals_sendbuf = VBuffer(nothing)
    end

    M = MPI.Bcast(M, root, comm)

    # send buffer sizes
    n_elements = MPI.Scatter(col_ranges_sendbuf, Ti, comm)[1]

    # row, col and values buffers
    colptrs = Vector{Ti}(undef, n_elements)
    rowvals = Vector{Ti}(undef, n_elements)
    nzvals = Vector{Tv}(undef, n_elements)

    # send col, row and values buffers
    MPI.Scatterv!(colptrs_sendbuf, colptrs, comm)
    MPI.Scatterv!(rowvals_sendbuf, rowvals, comm)
    MPI.Scatterv!(nzvals_sendbuf, nzvals, comm)

    # reconstruct A
    A = sparse(rowvals, colptrs, nzvals)

    i_range = myrange(M, comm_size, rank + 1)

    z = zero(Tv)
    @inbounds for i in i_range
        s = z
        if i > A.n
            break
        end
        @inbounds for k in nzrange(A, i)
            j = A.rowval[k]
            v = A.nzval[k]
            s += v * x[j]
        end
        y[i] = s
    end
    MPI.Reduce!(y, +, comm)
    return nothing
end

# ------------------------
# Main
# ------------------------
function main()
    N = 10000000
    MPI.Init()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    root = 0

    # Root process creates data

    if rank == root
        x = rand(N)
        A = sprand(N, N, 1 / N / sqrt(N))
    else
        A = SparseMatrixCSC{Float64,Int}(undef, N, N)
        x = Vector{Float64}(undef, N)
    end

    # Local computation

    y = zeros(Float64, size(A, 1))
    t_mul_MPI = 0.0
    t1 = 0.0
    for iter ∈ 1:2
        if iter == 2
            y = zeros(Float64, size(A, 1))
            t1 = Base.time()
        end
        CSR_mul_MPI!(y, A, x, comm)
        t_mul_MPI = Base.time() - t1
    end
    # Final check on root
    if rank == root
        t0 = 0.0
        t_mul = 0.0
        reference = similar(y)
        for i in 1:2
            if i == 2
                t0 = Base.time()
            end
            mul!(reference, A', x)  # note A' here assumes transpose, check your logic
            t_mul = Base.time() - t0
        end
        println("Error norm: ", norm(y - reference))
        println("Execution for MPI: ", t_mul_MPI)
        println("Execution time for mul: ", t_mul)
    end
    MPI.Finalize()
end


main()
