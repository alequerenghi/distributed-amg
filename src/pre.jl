struct AMG_level{Tv, Ti}
     A::SparseMatrixCSC{Tv,Ti}
     M::SparseMatrixCSC{Tv,Ti}
    Md::Vector{Tv}
     P::SparseMatrixCSC{Tv,Ti}
    Pᵀ::SparseMatrixCSC{Tv,Ti}
     x::Vector{Tv}
     xJacobi::Vector{Tv}
     b::Vector{Tv}
     r::Vector{Tv}
    function AMG_level{Tv, Ti}(A::SparseMatrixCSC{Tv,Ti}, P::SparseMatrixCSC{Tv,Ti}, ω::Tv) where {Tv, Ti}
        N = size(A, 2)
        x = zeros(Tv, N)
        xJacobi = zeros(Tv, N)
        b = zeros(Tv, N)
        r = zeros(Tv, N)
        Pᵀ = sparse(P')
        M, Md = smoother_op(A, ω)
        return new(A, M, Md, P, Pᵀ, x, xJacobi, b, r)
    end
end
AMG_level(A::SparseMatrixCSC{Tv,Ti}, P::SparseMatrixCSC{Tv,Ti}, ω::Tv) where {Tv, Ti} = AMG_level{Tv, Ti}(A, P, ω)

struct AMG_data{Tv, Ti}
    n_levels::Int
      levels::Vector{AMG_level{Tv, Ti}}
          A₀::SuiteSparse.UMFPACK.UmfpackLU{Tv,Ti}
    function AMG_data{Tv, Ti}(levels::Vector{AMG_level{Tv, Ti}}, A₀::SuiteSparse.UMFPACK.UmfpackLU{Tv,Ti}) where {Tv, Ti}
        n_levels = length(levels)
        return new(n_levels, levels, A₀)
    end
end
AMG_data(levels::Vector{AMG_level{Tv, Ti}}, A₀::SuiteSparse.UMFPACK.UmfpackLU{Tv,Ti}) where {Tv, Ti} = AMG_data{Tv, Ti}(levels, A₀)

function AMG_size(AMG)
    s = Base.summarysize(AMG.A₀)
    for l in eachindex(AMG.levels)
        s += Base.summarysize(AMG.levels[l])
    end
    return s
end

function nzr(A::SparseMatrixCSC{Tv,Ti}, i::Ti) where {Tv,Ti}
    u = one(Ti)
    return A.colptr[i] : ( A.colptr[i+u]-u )
end

function nzr_cuda(A::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, i::Ti) where {Tv, Ti}
    colptr_cpu = Array(A.colPtr)  # Transfer to CPU
    u = one(Ti)
    return colptr_cpu[i] : (colptr_cpu[i + u] - u)
end



function rowrange(A::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    return one(Ti) : convert(Ti, A.m)
end
