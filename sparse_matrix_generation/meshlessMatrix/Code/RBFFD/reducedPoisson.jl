struct ReducedPoisson
    A::SparseMatrixCSC{Float64, Int32}
    w::Vector{Float64}
    reducedNodes::BitVector
end

function getReducedPoisson(∂, λ_ILU; RHS = ∂[4].A_known*ones(∂[4].A_known.n) )
    @printf("Poisson compatibility:\n")
    n_known   = size(∂[4].A_known,   2)
    n_unknown = size(∂[4].A_unknown, 2)
    selected_node = argmax( abs.( RHS ) )

    j_to_keep = trues(n_unknown)
    j_to_keep[selected_node] = false
    RHS_w     = -Vector( ∂[4].A_unknown[selected_node, j_to_keep] )
    A         = ∂[4].A_unknown[j_to_keep, j_to_keep]
    At        =  sparse(A')

    @printf("ILU At... ")
    ILU_At, ratio = ILU(At, λ_ILU)
    reltol_w = 1e-11 * norm(ILU_At\RHS_w)
    @printf("  Reltol   = %.1e\n", reltol_w)
    w_reduced  = bicgstabl(At, RHS_w, 2, Pl = ILU_At, reltol=0.0, abstol=reltol_w, log=false) #max_mv_products=100,
    norm_w_red = norm(At*w_reduced-RHS_w) / norm(RHS_w)
    @printf("  Residual = %.1e\n", norm_w_red)
    w = ones(n_unknown)
    w[j_to_keep] .= w_reduced

    return ReducedPoisson(A, w, j_to_keep)
end

function updateRHS!(RHS, reduction::ReducedPoisson)
    RHS .-= dot(reduction.w, RHS) / sum(reduction.w)
    return nothing
end

# wᵀ(v1 + coeff * v2) = 0
getCompatibilityCoefficient(v1, v2, reduction::ReducedPoisson) = -dot(reduction.w, v1) / dot(reduction.w, v2)

# wᵀ(RHS_T + α*RHS_αT) = 0
# function RHS_correction_T!(RHS_T, RHS_αT, w)
#     α = -dot(w, RHS_T) / dot(w, RHS_αT)
#     RHS_T .+= α*RHS_αT
#     return α
# end
