function inner_outer_mul!(y, weights, repetitions_∇², A_outer, A_inner, v, temp_mv_product)
    mul!(y, A_inner, v)
    result_is_in_y = true
    for i = 2 : repetitions_∇²
        if iseven(i)
            mul!(temp_mv_product, A_outer, y)
            result_is_in_y = false
        else
            mul!(y, A_outer, temp_mv_product)
            result_is_in_y = true
        end
    end
    if !result_is_in_y
        y .= temp_mv_product
    end
    y .*= weights
    return nothing
end

struct ImplicitSmoothOperator
    coupledMatrix::SparseMatrixCSC{Float64, Int32}
    weights::Vector{Float64}
    repetitions∇²::Integer
    ∇²noBcInternalC::SparseMatrixCSC{Float64, Int32}
    ∇²trueBcInternalC::SparseMatrixCSC{Float64, Int32}
    RHS0::Vector{Float64}
    tempVector::Vector{Float64}
    function SmoothOperator(coupledMatrix::SparseMatrixCSC{Float64, Int32}, weights::Vector, repetitions∇²::Integer, ∇²noBcOperator::∂Operator, ∇²trueBcOperator::∂Operator, boundaryData::BoundaryData)
        ∇²noBcInternalC = ∇²noBcOperator.A_unknown
        ∇²trueBcInternalC = ∇²trueBcOperator.A_unknown
        ∇²trueBcBoundaryC = ∇²trueBcOperator.A_known
        n = size(∇²trueBcInternalC, 1)
        RHS0       = zeros(n)
        tempVector = zeros(n)
        inner_outer_mul!(RHS0, weights, repetitions_∇², ∇²noBcInternalC, ∇²trueBcBoundaryC, boundaryData.γ, tempVector)
        return new(coupledMatrix, weights,  repetitions∇²,  ∇²noBcInternalC, ∇²trueBcInternalC, RHS0, tempVector)
    end
end

function updateRHSVector!(RHS, ISO::ImplicitSmoothOperator)
    RHS .+= ISO.RHS0
    return nothing
end

import LinearAlgebra.mul!
function mul!(y::AbstractVector, ISO::ImplicitSmoothOperator, v::AbstractVector)
    inner_outer_mul!(y, ISO.weights, ISO.repetitions∇², ISO.∇²noBcInternalC, ISO.∇²trueBcInternalC, v, ISO.tempVector)
    y .*= -1
    mul!(ISO.tempVector, ISO.coupledMatrix, v)
    y .+= ISO.tempVector
    return nothing
end

import Base.*
function *(ISO::ImplicitSmoothOperator, v::AbstractVector)
    y = similar(v)
    mul!(y, ISO, v)
    return y
end
Base.eltype(ISO::ImplicitSmoothOperator)  = eltype(ISO.∇²trueBcInternalC)
Base.size(ISO::ImplicitSmoothOperator, d) =   size(ISO.∇²trueBcInternalC, d)
