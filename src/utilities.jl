normalized_residuals(A, x, b) = norm(A' * x - b) / norm(b)
AMG_normalized_residuals(AMG) = normalized_residuals(AMG.levels[1].A, AMG.levels[1].x, AMG.levels[1].b)

function expand_colptr!(colvals::Vector{Ti}, A::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    N = size(A, 2)
    ptr = 1
    for i in 1:N
        for _ in nzrange(A, i)
            colvals[ptr] = i
            ptr += 1
        end
    end
end

get_types(AMG::AMG_data{Tv,Ti}) where {Tv,Ti} = (Tv, Ti)