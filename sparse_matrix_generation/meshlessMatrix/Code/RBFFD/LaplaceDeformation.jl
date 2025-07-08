function updateLaplaceDeformation!(fullGeometry::FullGeometry, problemParameters, RBFFDparametersField::RBF_FD_parameters)

    Ntarget   = getNumberOfNodes(problemParameters.nodesIndex)
    modesFile = getModesFile(Ntarget)
    modes     = readMatrix(modesFile, Float32)

    nodeData, spacePartition, geometryParameters, spacingParameters = getFullGeometryComponents(fullGeometry)

    boundaryData = BoundaryData(nodeData, :Neumann)
    for ixDesignVariable in eachindex(designVariables)
        #boundaryData.γ .+= problemParameters.designVariables[ixDesignVariable] * modes[:,ixDesignVariable]
    end
    boundaryData.γ .= 0.05

    ∂φ = RBF_FD(RBFFDparametersField, nodeData, boundaryData, spacePartition)
    reduction_φ = getReducedPoisson(∂φ, 0.005)
    ∇²φ = reduction_φ.A
    ILU_∇²φ, ratio = ILU(∇²φ, 0.0025) #0.0025

    φ = zeros(nodeData.N_internal_nodes)

    RHS = -∂φ[4].A_known * boundaryData.γ
    updateRHS!(RHS, reduction_φ)
    RHS_reduced = RHS[reduction_φ.reducedNodes]

    reltol = 1e-6
    φ[reduction_φ.reducedNodes] .= bicgstabl(∇²φ, RHS_reduced, 2, Pl=ILU_∇²φ, reltol=reltol, log=false)

    # Internal + boundary displacements
    boundaryNodes = nodeData.xyz[nodeData.is_boundary,:]
    ∂boundary = RBF_FD(RBFFDparametersField, nodeData, boundaryData, spacePartition, boundaryNodes)
    internalDisplacement = [ (        ∂φ[dim].A_unknown*φ +        ∂φ[dim].A_known*boundaryData.γ ) for dim = 1:3 ]
    boundaryDisplacement = [ ( ∂boundary[dim].A_unknown*φ + ∂boundary[dim].A_known*boundaryData.γ ) for dim = 1:3 ]
    for dim = 1:3
        nodeData.xyz[.!nodeData.is_boundary,dim] .+= internalDisplacement[dim]
        nodeData.xyz[  nodeData.is_boundary,dim] .+= boundaryDisplacement[dim]
        for nodeId in axes(nodeData.xyz, 1)
            if nodeData.xyz[nodeId,dim] < 0
                nodeData.xyz[nodeId,dim] += 1
            end
            if nodeData.xyz[nodeId,dim] > 1
                nodeData.xyz[nodeId,dim] -= 1
            end
        end
    end
    space_inversion!(spacePartition, nodeData.xyz)

    #Normals correction
    boundaryData = BoundaryData(nodeData, :Dirichlet)
    boundaryNodes = nodeData.xyz[nodeData.is_boundary,:]
    ∂boundary = RBF_FD(RBFFDparametersField, nodeData, boundaryData, spacePartition, boundaryNodes)
    normals0 = copy(nodeData.boundary_normals)
    for i = 1:3
        for j = 1:3
            ∂inverseDisplacementⱼ∂xᵢ = ∂boundary[i].A_unknown*internalDisplacement[j] + ∂boundary[i].A_known*boundaryDisplacement[j]
            nodeData.boundary_normals[:,i] .-= ∂inverseDisplacementⱼ∂xᵢ .* normals0[:,j]
        end
    end
    for boundaryId in axes(nodeData.boundary_normals, 1)
        nodeData.boundary_normals[boundaryId,:] ./= norm(nodeData.boundary_normals[boundaryId,:])
    end

    return nothing
end

function getInternalDisplacement(∂u, boundaryDisplacement, ∇²u, ILU∇²u)
    RHS = -∂u[4].A_known * boundaryDisplacement
    internalDisplacement = bicgstabl(∇²u, RHS, 2, Pl=ILU∇²u, reltol=1e-6, log=false)
    return internalDisplacement
end

function updateVectorLaplaceDeformation!(fullGeometry::FullGeometry, problemParameters, RBFFDparametersField::RBF_FD_parameters)

    Ntarget   = getNumberOfNodes(problemParameters.nodesIndex)
    modesFile = getModesFile(Ntarget)
    modes     = readMatrix(modesFile, Float32)

    nodeData, spacePartition, geometryParameters, spacingParameters = getFullGeometryComponents(fullGeometry)
    boundaryNormals = nodeData.boundary_normals

    boundaryδ = zeros(nodeData.N_boundary_nodes)
    for ixDesignVariable in eachindex(problemParameters.designVariables)
        boundaryδ .+= problemParameters.designVariables[ixDesignVariable] * modes[:,ixDesignVariable]
    end
    boundaryDisplacement = [ ( boundaryδ .* boundaryNormals[:,dim] ) for dim = 1:3 ]

    boundaryData = BoundaryData(nodeData, :Dirichlet)
    ∂u = RBF_FD(RBFFDparametersField, nodeData, boundaryData, spacePartition)
    ∇²u = ∂u[4].A_unknown
    ILU∇²u, ratio = ILU(∇²u, 0.0025)
    internalDisplacement = [ getInternalDisplacement(∂u, boundaryDisplacement[dim], ∇²u, ILU∇²u) for dim = 1:3 ]

    for dim = 1:3
        nodeData.xyz[.!nodeData.is_boundary,dim] .+= internalDisplacement[dim]
        nodeData.xyz[  nodeData.is_boundary,dim] .+= boundaryDisplacement[dim]
        for nodeId in axes(nodeData.xyz, 1)
            if nodeData.xyz[nodeId,dim] < 0
                nodeData.xyz[nodeId,dim] += 1
            end
            if nodeData.xyz[nodeId,dim] > 1
                nodeData.xyz[nodeId,dim] -= 1
            end
        end
    end
    space_inversion!(spacePartition, nodeData.xyz)

    #Normals correction
    boundaryNodes = nodeData.xyz[nodeData.is_boundary,:]
    ∂boundary = RBF_FD(RBFFDparametersField, nodeData, boundaryData, spacePartition, boundaryNodes)
    normals0 = copy(nodeData.boundary_normals)
    for i = 1:3
        for j = 1:3
            ∂inverseDisplacementⱼ∂xᵢ = ∂boundary[i].A_unknown*internalDisplacement[j] + ∂boundary[i].A_known*boundaryDisplacement[j]
            nodeData.boundary_normals[:,i] .-= ∂inverseDisplacementⱼ∂xᵢ .* normals0[:,j]
        end
    end
    for boundaryId in axes(nodeData.boundary_normals, 1)
        nodeData.boundary_normals[boundaryId,:] ./= norm(nodeData.boundary_normals[boundaryId,:])
    end

    return nothing
end