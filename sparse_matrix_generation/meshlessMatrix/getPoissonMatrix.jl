function getPoissonMatrix(problemParameters)

    P      = 3
    n_to_m = 2.0
    ε      = 0.35
    Δt     = 0.1

    Ntarget         = getNumberOfNodes(problemParameters.nodesIndex)
    numberOfModules = problemParameters.numberOfModules
    ReTarget        = problemParameters.Re
    
    nodeDataFile = getNodeDataFile(Ntarget, numberOfModules)
    resultsFile  = getResultsFile(Ntarget, numberOfModules, ReTarget, "uvwp")
    
    fullGeometry = getFullGeometry(problemParameters.TPMStype, nodeDataFile,
                                   problemParameters.generateNodes, Ntarget,
                                   writeNodesToMATLABflag = problemParameters.writeMATLAB,
                                   numberOfModules = problemParameters.numberOfModules)

    RBFFDparametersField = RBF_FD_parameters(P, n_to_m=n_to_m, ε_adimensional=ε)
    #neighborIndices = getRBFFDNeighborIndices(RBFFDparametersField, fullGeometry.nodeData, fullGeometry.spacePartition)

    #updateVectorLaplaceDeformation!(fullGeometry, problemParameters, RBFFDparametersField)

    nodeData, spacePartition, geometryParameters, spacingParameters = getFullGeometryComponents(fullGeometry)
    #writeNodesToMATLAB(nodeData)

    #geometryParameters.volume    = getVolume(nodeData, spacePartition, spacingParameters)
    #geometryParameters.inletArea = getInletArea(nodeData, spacePartition, spacingParameters)
    
    ffBoundaryConditions = getFFboundaryConditions(geometryParameters, problemParameters)
    ffBoundaryData = FFboundaryData(nodeData)
    updateBoundaryData!(ffBoundaryData, nodeData, ffBoundaryConditions)

    #∂U = RBF_FD(RBFFDparametersField, nodeData, ffBoundaryData.uvw[1], spacePartition) #RBF_FD_FixedNeighbors(RBFFDparametersField, nodeData, ffBoundaryData.uvw[1], spacePartition, neighborIndices)
    ∂φ = RBF_FD(RBFFDparametersField, nodeData, ffBoundaryData.φ     , spacePartition) #RBF_FD_FixedNeighbors(RBFFDparametersField, nodeData, ffBoundaryData.φ     , spacePartition, neighborIndices)
    ∇²φ = ∂φ[4].A_unknown
    
    return ∇²φ
end
