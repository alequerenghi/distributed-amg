# y += c*(M*x) (c scalar)
function plus_mul!(y::Vector{Tv}, c::Number, M::SparseMatrixCSC{Tv,Ti}, x::Vector{Tv}) where {Tv,Ti}
    columns = M.n
    @inbounds @fastmath for j = 1 : columns
        k_start = M.colptr[j]
        k_end   = M.colptr[j+1] - 1
        xj      = c*x[j]
        for k = k_start : k_end
            i = M.rowval[k]
            v = M.nzval[k]
            y[i] += v * xj
        end
    end
    return nothing
end
plus_mul!(y::Vector{Tv}, M::SparseMatrixCSC{Tv,Ti}, x::Vector{Tv}) where {Tv,Ti} = plus_mul!(y, 1, M, x)
