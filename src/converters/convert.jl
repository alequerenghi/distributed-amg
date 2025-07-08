using CUDA
function convert_to_cusparse!(sparse_matrix)
    # Convert Julia's SparseMatrixCSC to CUDA CuSparseMatrixCSC
    sparse_matrix_32 = SparseMatrixCSC{Float32, Int32}(sparse_matrix)

    return CUSPARSE.CuSparseMatrixCSC(sparse_matrix_32)
end

function convert_to_cuarray!(array)
    array_32 = Vector{Float32}(array)

    return CuArray(array_32)
end

mutable struct AMG_level_gpu{Tv, Ti}
    A::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}
    M::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}
    Md::CuArray{Tv}
    P::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}
    Pᵀ::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}
    x::CuArray{Tv}
    xJacobi::CuArray{Tv}
    b::CuArray{Tv}
    r::CuArray{Tv}
end
function AMG_level_gpu(A::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, M::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, Md::CuArray{Tv}, P::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, Pᵀ::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, x::CuArray{Tv}, xJacobi::CuArray{Tv}, b::CuArray{Tv}, r::CuArray{Tv}) where {Tv, Ti}
    return AMG_level_gpu{Tv, Ti}(A, M, Md, P, Pᵀ, x, xJacobi, b, r)
end

mutable struct AMG_data_gpu{Tv, Ti, TvA, TiA}
    n_levels::Int
    levels::Vector{AMG_level_gpu{Tv, Ti}}
    A₀::SuiteSparse.UMFPACK.UmfpackLU{TvA, TiA}  # Allowing different numeric types
end

function AMG_data_gpu(levels::Vector{AMG_level_gpu{Tv, Ti}}, A₀::SuiteSparse.UMFPACK.UmfpackLU{TvA, TiA}) where {Tv, Ti, TvA, TiA}
    return AMG_data_gpu{Tv, Ti, TvA, TiA}(length(levels), levels, A₀)
end

function convert_amg_level_to_gpu!(level::AMG_level{Tv, Ti}) where {Tv, Ti}
    return AMG_level_gpu(
        convert_to_cusparse!(level.A),
        convert_to_cusparse!(level.M),
        convert_to_cuarray!(level.Md),
        convert_to_cusparse!(level.P),
        convert_to_cusparse!(level.Pᵀ),
        convert_to_cuarray!(level.x),
        convert_to_cuarray!(level.xJacobi),
        convert_to_cuarray!(level.b),
        convert_to_cuarray!(level.r),
    )
end

function convert_amg_data_to_gpu!(amg_data::AMG_data{Tv, Ti}) where {Tv, Ti}
    gpu_levels = map(convert_amg_level_to_gpu!, amg_data.levels)

    return AMG_data_gpu(amg_data.n_levels, gpu_levels, amg_data.A₀)
end


using CUDA

function convert_from_cusparse!(gpu_sparse_matrix::CUSPARSE.CuSparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
    # Convert CUDA CuSparseMatrixCSC back to SparseMatrixCSC
    cpu_sparse_matrix = SparseMatrixCSC(
        Int64.(gpu_sparse_matrix.rowptr),
        Int64.(gpu_sparse_matrix.colptr),
        Float64.(gpu_sparse_matrix.nzval),
        gpu_sparse_matrix.m,
        gpu_sparse_matrix.n
    )
    return cpu_sparse_matrix
end

function convert_from_cuarray!(gpu_array::CuArray{Tv}) where {Tv}
    # Convert CuArray back to standard Julia array with Float64 elements
    cpu_array = Vector{Float64}(gpu_array)
    return cpu_array
end

function convert_amg_level_to_cpu!(gpu_level::AMG_level_gpu{Tv, Ti}) where {Tv, Ti}
    return AMG_level(
        convert_from_cusparse!(gpu_level.A),
        convert_from_cusparse!(gpu_level.M),
        convert_from_cuarray!(gpu_level.Md),
        convert_from_cusparse!(gpu_level.P),
        convert_from_cusparse!(gpu_level.Pᵀ),
        convert_from_cuarray!(gpu_level.x),
        convert_from_cuarray!(gpu_level.xJacobi),
        convert_from_cuarray!(gpu_level.b),
        convert_from_cuarray!(gpu_level.r),
    )
end

function convert_amg_data_to_cpu!(gpu_amg_data::AMG_data_gpu{Tv, Ti}) where {Tv, Ti}
    cpu_levels = map(convert_amg_level_to_cpu!, gpu_amg_data.levels)

    return AMG_data(gpu_amg_data.n_levels, cpu_levels, gpu_amg_data.A₀)
end
