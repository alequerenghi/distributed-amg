const GearField = Vector{Vector{Float64}}
Gear_field(n)   = [ zeros(n) for i=1:2 ]
function ij_Gear(k)
    i = (k % 2) + 1
    j = 3 - i
    return i, j
end
struct FFsolution
    uvw::Vector{GearField}
      p::Vector{Float64}
end
function FFsolution(nodeData)
    n = nodeData.N_internal_nodes
    uvw = [ Gear_field(n) for dim = 1:3 ]
    p   = zeros(n)
    return FFsolution(uvw, p)
end
function writeFFsolutionToMATLAB(ffSolution::FFsolution)
    MATLABpath = getMATLABpath()
    write_array(ffSolution.uvw[1][1], joinpath(MATLABpath, "u.dat"))
    write_array(ffSolution.uvw[2][1], joinpath(MATLABpath, "v.dat"))
    write_array(ffSolution.uvw[3][1], joinpath(MATLABpath, "w.dat"))
    write_array(ffSolution.p,         joinpath(MATLABpath, "p.dat"))
    return nothing
end
struct Projection
    φ  ::Vector{Float64}
    div::Vector{Float64}
    function Projection(nodeData)
        n = nodeData.N_internal_nodes
        φ   = zeros(n)
        div = zeros(n)
        return new(φ, div)
    end
end

function aI_plus_b∇²(a, b, ∂)
    ∇²      = ∂[4].A_unknown
    columns = ∇².n
    v_out   = copy(∇².nzval)
    v_out  *= b
    @inbounds @fastmath for j = 1 : columns
        k_start = ∇².colptr[j]
        k_end   = ∇².colptr[j+1] - 1
        for k = k_start : k_end
            i = ∇².rowval[k]
            if i==j
                v_out[k] += a
            end
        end
    end
    return v_out
end

function b∇²_RHS(b, ∂, γ)
    v  = ∂[4].A_known * γ
    v *= b
    return v
end

function ∂t_RHS!(RHS, f, Δt, last, oldest)
    #oldest = ix_Gear[1] # oldest computed
    #last   = ix_Gear[2] # last computed
    a = 2.0/Δt
    b = 0.5/Δt
    @inbounds @fastmath for i in eachindex(RHS)
        RHS[i] += a*f[last][i] - b*f[oldest][i]
    end
    return nothing
end

function u∇_RHS!(RHS, uvw, ∂, γ, last, temp)
    for dim = 1 : 3
        mul!(temp, ∂[dim].A_known, γ) # temp = ∂[dim].A_known*γ
        @inbounds @fastmath for i in eachindex(RHS)
            RHS[i] -= uvw[dim][last][i] * temp[i]
        end
    end
    return nothing
end

function ∇p_RHS!(RHS, ∂p, p, γ, dim)
    plus_mul!(RHS, -1, ∂p[dim].A_unknown, p)
    plus_mul!(RHS, -1, ∂p[dim].A_known  , γ)
    return nothing
end

function div_u!(div, ∂U, uvw, boundary_data_uvw, last)
    div .= 0
    for dim = 1 : 3
        plus_mul!(div, ∂U[dim].A_unknown, uvw[dim][last])
        plus_mul!(div, ∂U[dim].A_known,   boundary_data_uvw[dim].γ)
    end
    return nothing
end

function uvw_correction!(uvw, ∂φ, φ, last)
    for dim = 1 : 3
        plus_mul!(uvw[dim][last], -1, ∂φ[dim].A_unknown, φ)
        # plus_mul!(uvw[dim][last], -1, ∂φ[dim].A_known, γ) # ma questo non dovrebbe servire mai in quanto γ_φ è sempre 0
    end
    return nothing
end

function pressure_update!(p, φ, γ, Δt)
    a = γ/Δt
    @inbounds @fastmath for i in eachindex(p)
        p[i] += a * φ[i]
    end
    return nothing
end

function updateFullProjection!(uvw, last, p, projection, ∂U, ∂φ, ILU∇²φ, ffBoundaryData, γ_pressure, Δt)
    div_u!(projection.div, ∂U, uvw, ffBoundaryData.uvw, last)
    histφ = bicgstabl!(projection.φ, ∂φ[4].A_unknown, projection.div, 2, Pl=ILU∇²φ, reltol=1e-7, log=true)[2]
    uvw_correction!(uvw, ∂φ, projection.φ, last)
    pressure_update!(p, projection.φ, γ_pressure, Δt)
    #p .-= minimum(p)
    return histφ.iters
end

function advect_LHS!(LHS, uvw, ∂, last)
    @inbounds @fastmath for ix ∈ eachindex(LHS.nzval)
        i = LHS.rowval[ix]
        for dim = 1 : 3
            ui = uvw[dim][last][i]
            LHS.nzval[ix] += ui * ∂[dim].A_unknown.nzval[ix]
        end
    end
    return nothing
end

function updateHyperviscosityLHS!(LHS, ∂hyperviscosity, weights)
    HV = ∂hyperviscosity.A_unknown
    for ix ∈ eachindex(HV.rowval)
        i = HV.rowval[ix]
        wi = weights[i]
        LHS[ix] -= wi * HV.nzval[ix]
    end
    return nothing
end

# function repeated_laplacian_smooth!(f, weights_vector, ∇²f::∂Operator, γ, matrix_∇²f_unknown_with_no_boundary_nodes, repetitions_∇², temp) # temp sono 2 vettori
#     #    ymul!(temp[1], ∇²f.A_unknown, f) NO!!!
#     plus_mul!(temp[1], ∇²f.A_known,   γ)
#     last_j = 1
#     for k = 2 : repetitions_∇²
#         i, j = ix_Gear(k)
#         plus_mul!(temp[j], matrix_∇²f_with_no_boundary_nodes, temp[i])
#         last_j = j
#     end
#     @inbounds @fastmath for ix in eachindex(f)
#         f[ix] += weights_vector[ix] * temp[last_j][ix]
#     end
#     return nothing
# end

function hyperviscosity_weights(δ, repetitions_∇², node_data)
    s = node_data.spacing[  .!node_data.is_boundary]
    #k = node_data.k_spacing[.!node_data.is_boundary]
    #s ./= k ?
    r = repetitions_∇²
    return ( δ*(-1)^(r+1) ) * (s .^ (2*r))
end

struct WorkingStructure
    v0  ::Vector{Float64}
    LHS ::SparseMatrixCSC{Float64, Int32}
    RHS0::Vector{Vector{Float64}}
    RHS ::Vector{Vector{Float64}}
    temp::Vector{Vector{Float64}}
end
function getWorkingStructure(∂U, ζDu, Δt, ffBoundaryData)
    v0   = aI_plus_b∇²(1.5/Δt, -ζDu, ∂U)     # vettore nzvals ∇² costante
    LHS  = sparse_container(∂U[4].A_unknown) # di lavoro, matrice sparsa dove colptr e rowval sono prese da ∂U[4].A_unknown e NON sono copie
    RHS0 = [ b∇²_RHS(ζDu, ∂U, ffBoundaryData.uvw[dim].γ) for dim = 1:3 ] # 3 vettori parte ∇² costante
    RHS  = deepcopy(RHS0) # 3 vettori RHS di lavoro
    temp = deepcopy(RHS0) # 3 vettori RHS di lavoro
    return WorkingStructure(v0, LHS, RHS0, RHS, temp)
end

struct WorkingStructureT
    LHS::SparseMatrixCSC{Float64, Int32}
    RHS0::Vector{Float64}
    RHS::Vector{Float64}
end
function getWorkingStructureT(∂T, uvw, ζDT, Δt, boundaryData)
    # LHS
    LHS = sparse_container(∂T[4].A_unknown) # di lavoro, matrice sparsa dove colptr e rowval sono prese da (arg) e NON sono copie
    LHS.nzval .= aI_plus_b∇²(1.0/Δt, -ζDT, ∂T)
    advect_LHS!(LHS, uvw, ∂T, 1)

    # RHS
    RHS0 = b∇²_RHS(ζDT, ∂T, boundaryData.γ)
    temp = deepcopy(RHS0) 
    u∇_RHS!(RHS0, uvw, ∂T, boundaryData.γ, 1, temp)
    
    return WorkingStructureT(LHS, RHS0, temp)
end

#=
function updateRHSrealPressure!(RHS, uvw, new, ∂U, tempV1, tempV2)
    Umix = [1 2;1 3;2 3]
    dirs = [2 1;3 1;3 2]
    for dim = 1:3
        mul!(tempV1, ∂U[dim].A_unknown, uvw[dim][new]) # 0 BC
        tempV1 .*= tempV1
        RHS .-= tempV1
        dimU1 = Umix[dim,1]
        dimU2 = Umix[dim,2]
        dir1  = dirs[dim,1]
        dir2  = dirs[dim,2]
        mul!(tempV1, ∂U[dir1].A_unknown, uvw[dimU1][new])
        mul!(tempV2, ∂U[dir2].A_unknown, uvw[dimU2][new])
        tempV1 .*= tempV2
        tempV1 .*= 2
        RHS .-= tempV1
    end
    return nothing
end

function setGammaRealPressure!(γ, ζDu, ∇²UonBoundary, uvw, new, αp, boundaryNormals, tempVectorBoundary)
    γ .= 0
    for dim = 1 : 3
        mul!(tempVectorBoundary, ∇²UonBoundary, uvw[dim][new])
        for i in eachindex(tempVectorBoundary)
            γ[i] += ζDu*boundaryNormals[i,dim]*tempVectorBoundary[i]
            if dim==1
                γ[i] -= αp*boundaryNormals[i,1]
            end
        end
    end
    return nothing
end

function getMatrix∇²UonBoundary(RBF_parameters_field, node_data, boundary_data, space_partition)
    RBF_parameters_field = RBF_FD_parameters(RBF_parameters_field.P_poly_degree, n_to_m=3, ε_adimensional=0.4)
    locations = node_data.xyz[node_data.is_boundary,:]
    ∂U = RBF_FD(RBF_parameters_field, node_data, boundary_data, space_partition, locations, true)[4]
    return ∂U.A_unknown
end
=#