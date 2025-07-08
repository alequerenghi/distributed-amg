function inner_outer_mul!(y, weights, repetitions_∇², A_outer, A_inner, v, temp_mv_product)
    mul!(y, A_inner, v)
    temp_mv_product .= y
    for i = 2 : repetitions_∇²
        mul!(y, A_outer, temp_mv_product)
        temp_mv_product .= y
    end
    y .*= weights
    return nothing
end

struct SmoothOperator
    weights::Vector{Float64}
    repetitions_∇²::Int
    ∇²_unknown_no_BC::SparseMatrixCSC{Float64, Int32}
    ∇²_operator_true_BC::∂Operator
    RHS0::Vector{Float64}
    temp_mv_product::Vector{Float64}
    function SmoothOperator(weights, repetitions_∇², ∇²_unknown_no_BC, ∇²_operator_true_BC, boundary_data)
        N_internal_nodes = size(∇²_unknown_no_BC, 1)
        RHS0             = zeros(N_internal_nodes)
        temp_mv_product  = zeros(N_internal_nodes)
        inner_outer_mul!(RHS0, weights, repetitions_∇², ∇²_unknown_no_BC, ∇²_operator_true_BC.A_known, boundary_data.γ, temp_mv_product)
        new(weights, repetitions_∇², ∇²_unknown_no_BC, ∇²_operator_true_BC, RHS0, temp_mv_product)
    end
end

import LinearAlgebra.mul!
function mul!(y::AbstractVector, SO::SmoothOperator, v::AbstractVector)
    inner_outer_mul!(y, SO.weights, SO.repetitions_∇², SO.∇²_unknown_no_BC, SO.∇²_operator_true_BC.A_unknown, v, SO.temp_mv_product)
    y .*= -1
    y .+= v
    return nothing
end

import Base.*
function *(SO::SmoothOperator,v::AbstractVector)
    y = copy(v)
    mul!(y, SO, v)
    return y
end
Base.eltype(SO::SmoothOperator)  = eltype(SO.∇²_unknown_no_BC)
Base.size(SO::SmoothOperator, d) = size(SO.∇²_unknown_no_BC, d)

function set_RHS_SO!(RHS, f, SO::SmoothOperator)
    RHS  .= f
    RHS .+= SO.RHS0
    return nothing
end






function inner_outer_mul_coupled!(y, weights, repetitions_∇², A_outer, A_inner, v, temp_mv_product)
    mul!(y, A_inner, v)
    temp_mv_product .= y
    for i = 2 : repetitions_∇²
        mul!(y, A_outer, temp_mv_product)
        temp_mv_product .= y
    end
    y .*= weights
    return nothing
end

struct SmoothOperatorCoupled
    weights::Vector{Float64}
    repetitions_∇²::Int
    coupledMatrix::SparseMatrixCSC{Float64, Int32}
    ∇²_unknown_no_BC::SparseMatrixCSC{Float64, Int32}
    ∇²_operator_true_BC::∂Operator
    temp_mv_product::Vector{Float64}
    temp0::Vector{Float64}
    function SmoothOperatorCoupled(weights, repetitions_∇², coupledMatrix, ∇²_unknown_no_BC, ∇²_operator_true_BC)
        N_internal_nodes = size(∇²_unknown_no_BC, 1)
        temp_mv_product  = zeros(N_internal_nodes)
        temp0  = zeros(N_internal_nodes)
        new(weights, repetitions_∇², coupledMatrix, ∇²_unknown_no_BC, ∇²_operator_true_BC, temp_mv_product, temp0)
    end
end

function mul!(y::AbstractVector, SO::SmoothOperatorCoupled, v::AbstractVector)
    mul!(y, SO.coupledMatrix, v)
    inner_outer_mul_coupled!(SO.temp0, SO.weights, SO.repetitions_∇², SO.∇²_unknown_no_BC, SO.∇²_operator_true_BC.A_unknown, v, SO.temp_mv_product)
    y .-= SO.temp0
    return nothing
end

function *(SO::SmoothOperatorCoupled,v::AbstractVector)
    y = copy(v)
    mul!(y, SO, v)
    return y
end
Base.eltype(SO::SmoothOperatorCoupled)  = eltype(SO.∇²_unknown_no_BC)
Base.size(SO::SmoothOperatorCoupled, d) = size(SO.∇²_unknown_no_BC, d)
