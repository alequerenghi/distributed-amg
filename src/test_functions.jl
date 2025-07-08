include("../AMG.jl")
include("power_library/PowerMonitor.jl")    
using .PowerMonitor
using CUDA, SparseArrays, LinearAlgebra, Test, NVTX

# CUDA kernel for CSC matrix-vector multiplication
function csr_mul_kernel!(y, colptr, rowval, nzval, x)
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



function CSR_mul_kernel_optimized!(y, colptr, rowval, nzval, x)
    idx = threadIdx().x + (blockIdx().x - 1) * blockDim().x

    if idx <= length(nzval)
        col = searchsortedlast(colptr, idx)  # Find the corresponding column for this non-zero element
        row = rowval[idx]
        v = nzval[idx]
        CUDA.atomic_add!(pointer(y, row), v * x[col])
    end
    return
end

function csc_vecmat_kernel!(y, colptr, rowval, nzval, x)
    col = threadIdx().x + (blockIdx().x - 1) * blockDim().x

    if col <= length(colptr) - 1
        k_start = colptr[col]
        k_end = colptr[col + 1] - 1
        for k in k_start:k_end
            row = rowval[k]
            val = nzval[k]
            CUDA.atomic_add!(pointer(y, row), val * x[col])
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


function csc_vecmat_transpose_kernel_optimized!(y, colptr, rowval, nzval, x)
    idx = threadIdx().x + (blockIdx().x - 1) * blockDim().x
    # Ensure idx does not exceed the number of non-zero elements
    if idx <= length(nzval)
        # Load data into registers to reduce memory latency
        val = nzval[idx]
        row = rowval[idx]

        # Find the column corresponding to this non-zero element using binary search
        col = find_column(colptr, idx)

        # Perform the multiplication
        temp = x[row] * val

        # Atomic add to accumulate the result in y[col]
        CUDA.atomic_add!(pointer(y, col), temp)
    end
    return
end

@inline function find_column(colptr, idx)
    lo, hi = 1, length(colptr) - 1
    while lo < hi
        mid = (lo + hi + 1) ÷ 2
        if idx < colptr[mid]
            hi = mid - 1
        else
            lo = mid
        end
    end
    return lo
end


function csc_vecmat_transpose_shared_kernel_optimized!(y, colptr, rowval, nzval, x)
    col = blockIdx().x

    if col <= length(colptr) - 1
        #shared memory for the column
        shared_sum = CUDA.@cuDynamicSharedMem(Float32, blockDim().x)
        shared_sum[threadIdx().x] = 0.0f0

        #get the range of the non-zero elements for this column
        k_start = colptr[col]
        k_end = colptr[col + 1] - 1
        
        # @cuprintf("Block %d, Thread %d: col=%d, k_start=%d, k_end=%d\n", blockIdx().x, threadIdx().x, col, k_start, k_end)
        #loop over the non-zero elements
        # Loop over the non-zero elements in this column
        for k in k_start: blockDim().x : k_end
            k_idx = k + threadIdx().x - 1
            if k_idx <= k_end
                row = rowval[k_idx]
                val = nzval[k_idx]
                shared_sum[threadIdx().x] += x[row] * val
            end
        end
        CUDA.sync_threads()

        # Parallel reduction in shared memory
        offset = blockDim().x ÷ 2
        while offset > 0
            if threadIdx().x <= offset && (threadIdx().x + offset) <= blockDim().x
                shared_sum[threadIdx().x] += shared_sum[threadIdx().x + offset]
            end
            CUDA.sync_threads()
            offset ÷= 2
        end

        #First thread writes the result to global memory
        if threadIdx().x == 1
            y[col] += shared_sum[1]
        end
    end
    return
end

function csc_vecmat_transpose_entrywise!(y, colptr, rowval, nzval, x)
    idx = threadIdx().x + (blockIdx().x - 1) * blockDim().x

    if idx <= length(nzval)
        # Find the column for this non-zero element
        col = searchsortedlast(colptr, idx)
        row = rowval[idx]
        val = nzval[idx]

        # Atomic add to accumulate the result in y[col]
        CUDA.atomic_add!(pointer(y, col), x[row] * val)
    end
    return
end



# GPU function for CSC multiplication
NVTX.@annotate function CSR_mul_2!(y::CuVector{Float32}, M::CUDA.CUSPARSE.CuSparseMatrixCSC{Float32, Int32}, x::CuVector{Float32})
    y .= 0f0  # Initialize y with zeros

    # Extract matrix components
    colptr = M.colPtr
    rowval = M.rowVal
    nzval = M.nzVal

    # Launch the kernel with 256 threads per block
    threads = 512
    blocks = blocks = cld(length(nzval), threads) # 4 blocks per column (adjust based on GPU capacity)
    @cuda threads=threads blocks=blocks csc_vecmat_transpose_entrywise!(y, colptr, rowval, nzval, x)
    return nothing
end


# CPU implementation of residuals
NVTX.@annotate function residuals!(r::Vector{Float32}, b::Vector{Float32}, A::SparseMatrixCSC{Float32, Int32}, x::Vector{Float32})
    CSR_mul!(r, A, x)
    @inbounds @fastmath for i ∈ eachindex(r)
        r[i] = b[i] - r[i]
    end
    return nothing
end

# GPU implementation of residuals
NVTX.@annotate function residuals_csc!(r::CuVector{Float32}, b::CuVector{Float32}, A::CUDA.CUSPARSE.CuSparseMatrixCSC{Float32, Int32}, x::CuVector{Float32})
    CSR_mul_2!(r, A, x)
    r .= b .- r
    return nothing
end

# Small 3x3 sparse matrix in CSC format
function create_small_sparse_matrix()
    # Define the sparse matrix:
    # [ 1  0  2 ]
    # [ 0  3  0 ]
    # [ 4  0  5 ]
    I = [1, 3, 2, 1, 3]                    # Row indices (1-based)
    J = [1, 1, 2, 3, 3]                    # Column indices (1-based)
    V = [1.0f0, 4.0f0, 3.0f0, 2.0f0, 5.0f0]  # Non-zero values

    # Create the sparse matrix in CSC format
    A_cpu = sparse(I, J, V, 3, 3)  # 3x3 matrix
    A_cpu_int32 = SparseMatrixCSC{Float32, Int32}(A_cpu)

    return A_cpu_int32
end

# Simple 3-element input vector
function create_small_input_vector()
    return Float32[1.0, 2.0, 3.0]  # [1, 2, 3]
end

function create_large_sparse_matrix(rows::Int, cols::Int, nnz::Int)
    # Random row and column indices
    I = rand(1:rows, nnz)
    J = rand(1:cols, nnz)
    V = rand(Float32, nnz)  # Random non-zero values

    # Create the sparse matrix in CSC format
    A_cpu = sparse(I, J, V, rows, cols)
    A_cpu_int32 = SparseMatrixCSC{Float32, Int32}(A_cpu)

    return A_cpu_int32
end

# Function to create a random input vector
function create_large_input_vector(size::Int)
    return rand(Float32, size)
end

# Function to select the dimension of the initial data
function select_initial_data(dim::Symbol)
    if dim == :small
        A_cpu = create_small_sparse_matrix()
        x_cpu = create_small_input_vector()
        b_cpu = Float32[7.0, 6.0, 19.0]  # Expected output for small matrix
    elseif dim == :large
        rows, cols, nnz = 5000, 5000, 3500  # Example dimensions for large matrix
        A_cpu = create_large_sparse_matrix(rows, cols, nnz)
        x_cpu = create_large_input_vector(cols)
        b_cpu = A_cpu * x_cpu  # Compute expected output for large matrix
    else
        error("Invalid dimension selected. Use :small or :large.")
    end
    return A_cpu, x_cpu, b_cpu
end

# Select the dimension of the initial data
dim = :large  # Change to :large for large data
println("Creating a ", dim, " matrix...")
A_cpu, x_cpu, b_cpu = select_initial_data(dim)



println("Sparse matrix (CSC format) on CPU:")
display(A_cpu)

# println("Input vector x (CPU): ", x_cpu)

# Expected output vector b (manual calculation)
# A * x = [1*1 + 0*2 + 2*3, 0*1 + 3*2 + 0*3, 4*1 + 0*2 + 5*3]
#       = [1 + 6, 6, 4 + 15]
#       = [7, 6, 19]
# println("Expected output (b): ", b_cpu)

# Create GPU versions of the matrix and vectors
A_gpu = CUDA.CUSPARSE.CuSparseMatrixCSC(A_cpu)
display(A_gpu)
x_gpu = cu(x_cpu)
b_gpu = cu(b_cpu)

# Compute residuals on CPU
r_cpu = similar(b_cpu)
@PowerMonitor.monitor_power_block "cpu_power_data.csv" begin
    residuals!(r_cpu, b_cpu, A_cpu, x_cpu)
end
# println("CPU residuals: ", r_cpu)

# Compute residuals on GPU
r_gpu = similar(b_gpu)
@PowerMonitor.monitor_power_block "gpu_power_data.csv" begin
    residuals_csc!(r_gpu, b_gpu, A_gpu, x_gpu)
end
# println("GPU residuals: ", Array(r_gpu))

# Compare CPU and GPU residuals
@test r_cpu ≈ Array(r_gpu) atol = 1e-5
println("Test passed: CPU and GPU residuals match!")

