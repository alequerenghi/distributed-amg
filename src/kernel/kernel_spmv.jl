function CSR_mul_kernel!(y, M_rowval, M_colptr, M_nzval, x, rows)
    row = threadIdx().x + (blockIdx().x - 1) * blockDim().x  # Global thread index
    if row <= rows
        sum = zero(eltype(y))
        row_start = M_colptr[row]
        row_end = M_colptr[row + 1] - 1

        @inbounds for idx in row_start:row_end
            col = M_rowval[idx]
            val = M_nzval[idx]
            sum += val * x[col]
        end

        y[row] = sum
    end
    return
end


# CUDA kernel for CSC matrix-vector multiplication
function CSR_mul_kernel_2!(y, colptr, rowval, nzval, x)
    row = threadIdx().x + (blockIdx().x - 1) * blockDim().x

    if row <= length(y)
        for col in 1:length(colptr) - 1
            k_start = colptr[col]
            k_end = colptr[col + 1] - 1
            for k in k_start:k_end
                if row == rowval[k]
                    v = nzval[k]
                    CUDA.atomic_add!(pointer(y, col), v * x[row])
                end
            end
        end
    end
    return
end

function csc_vecmat_transpose_kernel!(y, colptr, rowval, nzval, x)
    col = threadIdx().x + (blockIdx().x - 1) * blockDim().x

    if col <= length(colptr) - 1
        k_start = colptr[col]
        k_end = colptr[col + 1] - 1

        for k in k_start:k_end
            row = rowval[k]        # Row index of the non-zero element
            val = nzval[k]         # Value of the non-zero element
            CUDA.atomic_add!(pointer(y, col), x[row] * val)  # Multiply and accumulate in y[col]
        end
    end
    return
end
