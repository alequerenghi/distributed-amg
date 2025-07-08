include("../../AMG.jl")



function smooth!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv,Ti}
    x  = AMG.levels[l].x
    b  = AMG.levels[l].b
    M  = AMG.levels[l].M
    Md = AMG.levels[l].Md

    rows = size(M, 2)
    z    = zero(Tv)
    chunk_size = max(1, rows ÷ Threads.nthreads())
    @inbounds @fastmath for iter = 1 : n_iter
        tasks = []
        for i_start in 1:chunk_size:rows
            i_end = min(i_start + chunk_size - 1, rows)
            task = Threads.@spawn begin
                for i = i_start : i_end
                    k_start = M.colptr[i]
                    k_end   = M.colptr[i+1] - 1
                    s = z
                    for k = k_start : k_end
                        j = M.rowval[k]
                        v = M.nzval[k]
                        s += v*x[j]
                    end
                    x[i] = s + Md[i]*b[i]
                end
            end
            push!(tasks, task)
        end
        # Wait for all tasks to complete
        for task in tasks
            wait(task)
        end
    end
    return nothing
end

function smooth_gpu!(AMG::AMG_data_gpu{Tv, Ti}, l::Int, n_iter::Int) where {Tv, Ti}
    x  = AMG.levels[l].x
    b  = AMG.levels[l].b
    M  = AMG.levels[l].M
    Md = AMG.levels[l].Md

    rows = size(M, 2)
    z    = zero(Tv)

    # Define the CUDA kernel for a single iteration of smoothing
    function smooth_kernel!(x::CuDeviceVector{Tv}, b::CuDeviceVector{Tv}, 
                            colptr::CuDeviceVector{Ti}, rowval::CuDeviceVector{Ti}, 
                            nzval::CuDeviceVector{Tv}, Md::CuDeviceVector{Tv}, rows::Int)
        i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
        if i <= rows
            s = zero(Tv)
            k_start = colptr[i]
            k_end   = colptr[i+1] - 1
            for k in k_start:k_end
                j = rowval[k]
                v = nzval[k]
                s += v * x[j]
            end
            x[i] = s + Md[i] * b[i]
        end
        return nothing
    end

    # Launch the kernel for `n_iter` iterations
    threads_per_block = 256
    blocks_per_grid = cld(rows, threads_per_block)
    for iter = 1:n_iter
        @cuda threads=threads_per_block blocks=blocks_per_grid smooth_kernel!(
            x, b, M.colPtr, M.rowVal, M.nzVal, Md, rows
        )
    end
    return nothing
end

# test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
A = Laplace_2D_9P(2000)
# To use RBF-FD discretization of -∇²
# minus sign because A must be positive definite, transpose because it must be stored by rows
#A = sparse(-∇²')

# strong connections threshold
θ = 0.2

# over relaxation factor for Gauss-Seidel smoothing
ω = 1.0 #1.35

# Setup AMG
# interpolation_flag:
# 1 : direct interpolation
# 2 : standard interpolation

AMG_A = AMG_initialize(A, θ, ω, interpolation_flag=2, n_levels=5)
# Random solution
x0 = rand(size(A,1))
AMG_A.levels[1].b .= A'*x0
AMG_A.levels[1].x .= 0 # <= initial guess  1.this is the result that have to be returned

n_smooth   = 1  # number of (pre and post) smoothing iterations
N_AMG_iter = 20 # number of AMG iterations
r0 = AMG_normalized_residuals(AMG_A)
AMG_A_GPU = convert_amg_data_to_gpu!(AMG_A)

# Run CPU-based smoothing
smooth!(AMG_A, 1, n_smooth)

# Save and display the CPU result
x_cpu = deepcopy(AMG_A.levels[1].x)
println("CPU result (x):")
display(x_cpu)


# Run GPU-based smoothing
smooth_gpu!(AMG_A_GPU, 1, n_smooth)

# Copy GPU result back to CPU for display
x_gpu = CuArray(AMG_A_GPU.levels[1].x)
println("GPU result (x):")
display(x_gpu)
