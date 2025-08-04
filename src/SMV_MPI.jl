using MPI


@everywhere function smooth_MPI!(AMG::AMG_data{Tv,Ti}, l, n_iter, comm::MPI.Comm) where {Tv,Ti}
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


function CSR_mul_MPI!(y::Vector{Tv}, A::SparseMatrixCSC{Tv,Ti}, x::Vector{Tv}, comm::MPI.Comm) where {Tv,Ti}
    rank = MPI.Comm_rank(comm)
    comm_size = MPI.Comm_size(comm)

    MPI.Bcast!(x, comm)

    N = size(A, 2)
    i_range = myrange(N, comm_size, rank + 1)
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
