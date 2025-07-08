# ILU, threshold scaled with diagonal RMS value
function ILU(A, λ)
    d = diag(A)
    d_mean = sqrt( sum(d .^ 2) / length(d) )
    tol_ILU = λ * d_mean
    # τ=0 => LU completa | τ grande => precondizionatore diagonale inefficace
    ILU_A = ilu(A, τ=tol_ILU)
    ratio = ( nnz(ILU_A.L) + nnz(ILU_A.U) ) / nnz(A)
    
    @printf("ratio = %.2f\n", ratio)
    return ILU_A, ratio
end

# Truncated sparse square matrix multiplication with the same sparsity pattern of one of the input matrices
get_row_from_index(A::SparseMatrixCSC, index, index_next_column) = (index < index_next_column) ? A.rowval[index] : typemax(eltype(A.rowval))
function get_index_and_row_after_index_increment(A, index, index_next_column)
    index += 1
    row    = get_row_from_index(A, index, index_next_column)
    return index, row
end
function truncated_square_sparse_matrix_mul(A::SparseMatrixCSC, B::SparseMatrixCSC)
    C     = A * B
    nzval = zero(A.nzval)
    number_of_columns = A.n
    dummy_row = get_row_from_index(A, 1, 0)
    for column = 1 : number_of_columns
        ixA             = A.colptr[column]
        ixA_next_column = A.colptr[column+1]
        rowA            = get_row_from_index(A, ixA, ixA_next_column)
        for ixC = nzrange(C, column)
            if rowA == dummy_row
                break
            end
            rowC = C.rowval[ixC]
            while rowA < rowC
                ixA, rowA = get_index_and_row_after_index_increment(A, ixA, ixA_next_column)
            end
            if rowA == rowC
                nzval[ixA] = C.nzval[ixC]
            end
        end
    end
    return nzval
end