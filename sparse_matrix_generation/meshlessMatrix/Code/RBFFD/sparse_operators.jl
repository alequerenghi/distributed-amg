struct ∂Operator
    A_unknown::SparseMatrixCSC{Float64, Int32}
      A_known::SparseMatrixCSC{Float64, Int32}
end

struct SparseMatrixCSC_data
     m::Int64
     n::Int64
     colptr::Vector{Int32}
     rowval::Vector{Int32}
      nzval::Vector{Vector{Float64}}
    function SparseMatrixCSC_data(m, n, N_∂, number_of_coefficients)
        colptr =   zeros(  Int32, n+1)
        rowval =   zeros(  Int32, number_of_coefficients)
        nzval  = [ zeros(Float64, number_of_coefficients) for i∂=1:N_∂ ]
        return new(m, n, colptr, rowval, nzval)
    end
end
sparse_from_CSC_data(sp::SparseMatrixCSC_data, i∂) = SparseMatrixCSC(sp.m, sp.n, sp.colptr, sp.rowval, sp.nzval[i∂])

colptr_from_CSC_pointers(CSC_pointers) = cumsum([1 sum(CSC_pointers, dims=1)], dims=2)[:]
function cumsum_pointers!(CSC_pointers)
    tot = length(CSC_pointers)
    running_sum = 1
    for k = 1 : tot
        CSC_k = CSC_pointers[k]
        CSC_pointers[k] = running_sum
        running_sum += CSC_k
    end
    return nothing
end

# For working sparse matrix of transport
sparse_container(A) = SparseMatrixCSC(A.m, A.n, A.colptr, A.rowval, copy(A.nzval))

getInitialILU() = ilu(SparseMatrixCSC{Float64, Int32}(1,1,Int32[1,2],Int32[1],[1.0]))