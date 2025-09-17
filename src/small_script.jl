using SparseArrays, LinearAlgebra, MPI
include("poisson_2D_matrices.jl")

function split_count(N, n)
    q, r = divrem(N, n)
    [i <= r ? q + 1 : q for i in 1:n]
end

function boh(colptr::Vector{Int64}, sizes::Vector{Int64})::Vector{Int64}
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

function CSR_mul_MPI!(y::Vector{Tv}, A, x::Vector{Tv}, comm::MPI.Comm) where {Tv}
    rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)
    root = 0

    MPI.Bcast!(x, comm)

    time_scatter_A = Base.time()
    # BCAST A
    if rank == root
        M = size(A, 1)
        N = size(A, 2)
        sizes = split_count(N, comm_size)
        # println(Base.summarysize(sizes))
        col_ranges = boh(A.colptr, sizes)
        # println(Base.summarysize(col_ranges))

        # Could use findnz(A) but lets see
        colvals = Vector{Int64}(undef, length(A.rowval))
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
    n_elements = MPI.Scatter(col_ranges_sendbuf, Int64, comm)[1]

    # row, col and values buffers
    colptrs = Vector{Int64}(undef, n_elements)
    rowvals = Vector{Int64}(undef, n_elements)
    nzvals = Vector{Tv}(undef, n_elements)

    # send col, row and values buffers
    MPI.Scatterv!(colptrs_sendbuf, colptrs, comm)
    MPI.Scatterv!(rowvals_sendbuf, rowvals, comm)
    MPI.Scatterv!(nzvals_sendbuf, nzvals, comm)

    # reconstruct A
    A_local = sparse(rowvals, colptrs, nzvals)
    time_scatter_A = Base.time() - time_scatter_A

    # for i in 0:comm_size
    #     if rank == i
    #         println("Time to scatter A: $time_scatter_A")
    #     end
    #     MPI.Barrier(comm)
    # end
    # if rank == root
    #     println("Cazzo, hai mandato soltanto: ", Base.summarysize(A_local) / 1000000, "MB")
    # end
    i_range = myrange(M, comm_size, rank + 1)

    z = zero(Tv)
    @inbounds for i in i_range
        s = z
        if i > A_local.n
            break
        end
        @inbounds for k in nzrange(A_local, i)
            j = A_local.rowval[k]
            v = A_local.nzval[k]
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
    N = 25000000
    MPI.Init()
    comm = MPI.COMM_WORLD
    comm_rank = MPI.Comm_rank(comm)
    root = 0

    # Root process creates data

    if comm_rank == root
        A = sprand(N, N, 1 / N / sqrt(N))
        println("Questa è di $(Base.summarysize(A)/1000000)MB")
        x = rand(N)
    else
        A = nothing
        x = Vector{Float64}(undef, N)
    end

    # Local computation

    y = zeros(Float64, N)
    t_mul_MPI = 0.0
    t1 = Base.time()

    CSR_mul_MPI!(y, A, x, comm)
    t_mul_MPI = Base.time() - t1

    # Final check on root
    if comm_rank == root
        reference = similar(y)
        t0 = Base.time()
        mul!(reference, A', x)  # note A' here assumes transpose, check your logic
        t_mul = Base.time() - t0

        println("Error norm: ", norm(y - reference))
        println("Execution for MPI: ", t_mul_MPI)
        println("Execution time for mul: ", t_mul)
    end
    MPI.Finalize()
end


main()
