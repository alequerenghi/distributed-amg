include("../AMG.jl")


# ------------------------
# Main
# ------------------------
function main()
    N = 1000
    MPI.Init()
    comm = MPI.COMM_WORLD
    comm_rank = MPI.Comm_rank(comm)
    root = 0

    # Root process creates data

    if root == comm_rank
        A = sprand(N, N, 1 / N / sqrt(N))
        x = rand(N)
    else
        A = nothing
        x = Vector{Float64}(undef, N)
    end

    # Local computation
    y = Vector{Float64}(undef, N)

    A = broadcast_spm(A, comm, Float64, Int64)

    CSR_mul_MPI!(y, A, x, comm)
    if root == comm_rank
        test = similar(y)
        mul!(test, A', x)
        @assert test == y "mannaggia"
    end
    MPI.Finalize()
end


main()
