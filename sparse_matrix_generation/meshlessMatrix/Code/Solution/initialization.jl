function getFFsolutionViscous(nodeData, ∂U, ∂φ, ILU∇²φ, ffBoundaryData, ffParameters)::FFsolution
    @printf("Viscous initialization:\n")
    ffSolution = FFsolution(nodeData)

    @printf("  Solving for p...\n")
    RHS = -∂φ[4].A_known * ffBoundaryData.p.γ
    ffSolution.p .= bicgstabl(∂φ[4].A_unknown, RHS, 2, Pl=ILU∇²φ, reltol=1e-8, log=false)

    ∇²internal = ∂U[4].A_unknown
    ∇²boundary = ∂U[4].A_known
    @printf("  ILU u... ")
    ILU∇²internal, ratio = ILU(∇²internal, 0.005)
    for dim = 1 : 3
        @printf("  Solving for u%d...\n", dim)
        RHS .= 0
        ∇p_RHS!(RHS, ∂φ, ffSolution.p, ffBoundaryData.p.γ, dim) # -∇p
        #=
        if dim==1
            RHS .-= ffParameters.px # -px lungo x
        end
        =#
        RHS ./= -ffParameters.ζDu # ∇²u = ∇p / ζDu
        plus_mul!(RHS, -1, ∇²boundary, ffBoundaryData.uvw[dim].γ)
        bicgstabl!(ffSolution.uvw[dim][1], ∇²internal, RHS, 2, Pl=ILU∇²internal, reltol=1e-8)
        ffSolution.uvw[dim][2] .= ffSolution.uvw[dim][1]
    end
    return ffSolution
end

function saveFFsolution(ffSolution::FFsolution, ffBoundaryData::FFboundaryData, fileName)
    ensureFileCanBeWritten(fileName)
    save(fileName, "ffSolution", ffSolution, "ffBoundaryData", ffBoundaryData)
    return nothing
end

function getFFsolutionFromFile(fileName)::FFsolution
    ffSolution = load(fileName, "ffSolution")
    return ffSolution
end

function getFFboundaryDataFromFile(fileName)::FFboundaryData
    ffBoundaryData = load(fileName, "ffBoundaryData")
    return ffBoundaryData
end

#=
function interpolate_solution(nodeData, spacing_parameters, RBF_parameters_field,
                              read_results_file, read_nodeData_file, px)
    @printf("Interpolation...\n")

    uvw_read,
    p_read,
    ffBoundaryData_read = load(read_results_file,
                                "uvw",
                                "p",
                                "ffBoundaryData")

    nodeData_read,
    space_partition_read,
    geometry_parameters_read,
    spacing_parameters_read = load(read_nodeData_file,
    "nodeData", "space_partition", "geometry_parameters", "spacing_parameters")

    query_locations = nodeData.xyz[.!nodeData.is_boundary,:]

    # uvw
    uvw = [ Gear_field(nodeData.N_internal_nodes) for dim = 1:3 ]
    for dim = 1 : 3
        #∂ = RBF_FD(RBF_parameters_field, nodeData_read, ffBoundaryData_read.uvw[dim], space_partition_read, query_locations)[4]
        #plus_mul!(uvw[dim][1], ∂.A_unknown, uvw_read[dim][1])
        #plus_mul!(uvw[dim][1], ∂.A_known  , ffBoundaryData_read.uvw[dim].γ)
        uvw[dim][1] .= RBF_FD_interpolation(RBF_parameters_field, nodeData_read, ffBoundaryData_read.uvw[dim], space_partition_read, uvw_read[dim][1], query_locations)
        uvw[dim][2] .= uvw[dim][1]
    end
    #p = zeros(nodeData.N_internal_nodes)

    # # p
    # p = zeros(nodeData.N_internal_nodes)
    # ∂ = RBF_FD(RBF_parameters_field, nodeData_read, ffBoundaryData_read.p, space_partition_read, query_locations, spacing_parameters_read)[4]
    # plus_mul!(p, ∂.A_unknown, p_read)
    # plus_mul!(p, ∂.A_known  , ffBoundaryData_read.p.γ)
    #ffBoundaryData_read.p.γ .= -px*nodeData_read.boundary_normals[:,1]
    p = RBF_FD_interpolation(RBF_parameters_field, nodeData_read, ffBoundaryData_read.p, space_partition_read, p_read, query_locations)

    # # T
    # T = Gear_field(nodeData.N_internal_nodes)
    # ∂ = RBF_FD(RBF_parameters_field, nodeData_read, ffBoundaryData_read.T, space_partition_read, query_locations, spacing_parameters_read)[4]
    # plus_mul!(T[1], ∂.A_unknown, T_read[1])
    # plus_mul!(T[1], ∂.A_known  , ffBoundaryData_read.T.γ)
    # T[2] .= T[1]

    @printf("done.\n")
    return uvw, p
end


function getFFsolution(fullGeometry::FullGeometry, ffBoundaryData::FFboundaryData)::FFsolution
end


if     initialize == :viscous
    uvw, p = getFFsolutionViscous(nodeData, ∂φ, ∇²φ, ILU_∇²φ, reductionφ, ∂U, ffBoundaryData, ffParameters, px)
elseif initialize == :read
    uvw = [ Gear_field(nodeData.N_internal_nodes) for dim = 1:3 ]
    p   = zeros(nodeData.N_internal_nodes)
    uvwL, pL = load(resultsFileRead, "uvw", "p")
    for dim=1:3
        uvw[dim][1] .= uvwL[dim][1]
        uvw[dim][2] .= uvw[dim][1]
    end
    p .= pL
elseif initialize == :interpolate
    uvw, p = interpolate_solution(nodeData, spacingParameters, RBFFDparametersField,
                                resultsFileRead, nodeDataFileRead, px)
elseif initialize == :zero
    uvw = [ Gear_field(nodeData.N_internal_nodes) for dim = 1:3 ]
    p   = zeros(nodeData.N_internal_nodes)
end

=#