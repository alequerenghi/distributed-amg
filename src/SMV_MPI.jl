function smooth_MPI!(levels::Vector{AMG_level{Tv,Ti}}, l::Int, n_iter::Int, comm::MPI.Comm) where {Tv,Ti}
    x = levels[l].x
    b = levels[l].b
    M = levels[l].M
    Md = levels[l].Md
    y = levels[l].xJacobi

    @inbounds for _ ∈ 1:n_iter
        CSR_mul_MPI!(y, M, x, comm)
        x .= y .+ Md .* b
    end
    return nothing
end

function CSR_mul_MPI!(y::Vector{Tv}, A::SparseMatrixCSC{Tv,Ti}, x::Vector{Tv}, comm::MPI.Comm) where {Tv,Ti}
    comm_rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)
    root = 0

    MPI.Bcast!(x, comm)

    i_range = myrange(size(A, 2), comm_size, comm_rank + 1)
    y_local = Vector{Tv}(undef, length(i_range))

    z = zero(Tv)
    @inbounds for (i_y, i) ∈ enumerate(i_range)
        s = z
        for k in nzrange(A, i)
            j = A.rowval[k]
            v = A.nzval[k]
            s += v * x[j]
        end
        y_local[i_y] = s
    end
    if root == comm_rank
        sizes = compute_column_chunk(size(A, 2), comm_size)
        MPI.Gatherv!(MPI.IN_PLACE, VBuffer(y, sizes), comm)
    else
        MPI.Gatherv!(y_local, nothing, comm)
    end
    @views y[i_range] .= y_local
    return nothing
end

function residuals_MPI!(levels::Vector{AMG_level{Tv,Ti}}, l::Int, comm::MPI.Comm) where {Tv,Ti}
    A = levels[l].A
    x = levels[l].x
    b = levels[l].b
    r = levels[l].r

    CSR_mul_MPI!(r, A, x, comm)
    r .= b .- r
    return nothing
end

function correction_MPI!(levels::Vector{AMG_level{Tv,Ti}}, l::Int, comm::MPI.Comm) where {Tv,Ti}
    r = levels[l].r
    P = levels[l].P
    xₗ₊₁ = levels[l+1].x
    x = levels[l].x

    CSR_mul_MPI!(r, P, xₗ₊₁, comm)
    x .+= r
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