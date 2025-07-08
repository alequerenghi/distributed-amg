function solveU(problemParameters)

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

    ∂U = RBF_FD(RBFFDparametersField, nodeData, ffBoundaryData.uvw[1], spacePartition) #RBF_FD_FixedNeighbors(RBFFDparametersField, nodeData, ffBoundaryData.uvw[1], spacePartition, neighborIndices)
    ∂φ = RBF_FD(RBFFDparametersField, nodeData, ffBoundaryData.φ     , spacePartition) #RBF_FD_FixedNeighbors(RBFFDparametersField, nodeData, ffBoundaryData.φ     , spacePartition, neighborIndices)
    ∂p = ∂φ
    
    # Smoothing (hyperviscosity)
    #=
    smooth_uvw            = false
    smooth_p              = false 
    repetitions_smooth    = 3
    δ_smooth              = 4e-5 # 3 -> 5e-4
    #P_smooth              = 2
    #n_to_m_smooth         = 2.75
    if smooth_uvw || smooth_p
        #RBF_parameters_smooth = RBF_FD_parameters(P_smooth, n_to_m=n_to_m_smooth, ε_adimensional=0.5)
        weights_smooth        = hyperviscosity_weights(δ_smooth, repetitions_smooth, nodeData)
        #boundary_data_smooth  = BoundaryData(nodeData, :Neumann)
        #∇²_smooth             = RBF_FD(RBF_parameters_smooth, nodeData, boundary_data_smooth, spacePartition)[4].A_unknown
        #boundary_data_smooth  = 0
        mv_products = 2
        if smooth_p
            SO_p =   SmoothOperator(weights_smooth, mv_products, ∂φ[4].A_unknown, ∂p[5], ffBoundaryData.p)
        end
        if smooth_uvw
            SO_uvw = [ SmoothOperator(weights_smooth, mv_products, ∂φ[4].A_unknown, ∂U[5], ffBoundaryData.uvw[dim]) for dim = 1:3 ]
        end
    end
    #check_operator(∂uvw[dim], RBFFDparametersField, nodeData, ffBoundaryData.uvw[dim], show_errors=true)
    =#
    
    #reductionφ = getReducedPoisson(∂φ, 0.005)
    #volumeOverSurfaceRatio = getVolumeOverSurfaceRatio(∂φ, reductionφ)
    #geometryParameters.surfaceArea = geometryParameters.volume / volumeOverSurfaceRatio
    #updateReferenceLength!(geometryParameters)

    ffParameters       = getFFparameters(problemParameters, geometryParameters)
    ffSolution, ILU∇²φ = getInitialSolutionU!(problemParameters, ffParameters, nodeData, ffBoundaryData, ∂U, ∂φ)
    #writeFFsolutionToMATLAB(ffSolution)

    workingStructure = getWorkingStructure(∂U, ffParameters.ζDu, Δt, ffBoundaryData)
    GC.gc()

    solver_uvw = [ PreconditionedSolverData(reltol=1e-7) for dim = 1:3 ]
    Pl_U = getInitialILU()

    projection = Projection(nodeData)
    uvw        = ffSolution.uvw
    p          = ffSolution.p

    approximateReferenceVelocityWeights = getApproximateReferenceVelocityWeights(nodeData)
    fanningHistory = TwoValues()

    pIndices = getPressureGradientIndices(nodeData, 1, numberOfModules-1)

    thresholdRelativeDifferenceFanning = 1e-4

    timestep        = 0
    converged       = false
    stopComputation = false
    new, old = ij_Gear(timestep)
    while !stopComputation
        timestep += 1
        new, old = ij_Gear(timestep)

        γ_extrapolation = 0.0
        γ_pressure      = timestep < 20 ? 0.5 : 1.75 # 1.5

        for dim = 1 : 3
                    workingStructure.RHS[dim] .= workingStructure.RHS0[dim]                         # = ζDu·∇²𝐮
            ∂t_RHS!(workingStructure.RHS[dim], uvw[dim], Δt, old, new)                 # + [ 2𝐮ⁿ - .5𝐮ⁿ⁻¹ ] / Δt
            ∇p_RHS!(workingStructure.RHS[dim], ∂p, p, ffBoundaryData.p.γ, dim)         # - ∇p, tutto (accoppiamento esplicito con p)
            extrapolation!(uvw[dim][new], uvw[dim][old], γ_extrapolation) 
            update_factorize!(solver_uvw[dim], 2.0)                       # computes wheter to factorize or not, does not factorize anything
        end

        workingStructure.LHS.nzval .= workingStructure.v0 # (1.5/Δt)·I - ζDu·∇²𝐮
        advect_LHS!(workingStructure.LHS, uvw, ∂U, new) # + u∂𝐮/∂𝑥 + v∂𝐮/∂𝑦 + w∂𝐮/∂𝑧
        if any( [ solver_uvw[dim].factorize for dim=1:3 ] )
            @printf("ILU U... ")
            Pl_U, ratio_ILU = ILU(workingStructure.LHS, 0.04) # 0.03
        end

        @threads for dim = 1 : 3
            u∇_RHS!(workingStructure.RHS[dim], uvw, ∂U, ffBoundaryData.uvw[dim].γ, new, workingStructure.temp[dim]) # - ( u∂𝐮/∂𝑥 + v∂𝐮/∂𝑦 + w∂𝐮/∂𝑧 )
            #=
            if dim==1
                workingStructure.RHS[dim] .-= ffParameters.px
            end
            =#
            hist = bicgstabl!(uvw[dim][new], workingStructure.LHS, workingStructure.RHS[dim], 2, Pl=Pl_U, reltol=solver_uvw[dim].reltol, log=true)[2]
            update_iterations!(solver_uvw[dim], hist.iters)
            # smooth
            # if smooth_uvw
            #     set_RHS_SO!(workingStructure.RHS[dim], uvw[dim][new], SO_uvw[dim])
            #     histSO = bicgstabl!(uvw[dim][new], SO_uvw[dim], workingStructure.RHS[dim], 2, max_mv_products=20, log=true)[2]
            #     hyperviscosityIterationsUvw[dim] = histSO.iters
            # end
        end
        projectionPoissonIterations = updateFullProjection!(uvw, new, p, projection, ∂U, ∂φ, ILU∇²φ, ffBoundaryData, γ_pressure, Δt)

        # hyperviscosityIterationsP = 0
        # if smooth_p
        #     set_RHS_SO!(projection.φ, p, SO_p)
        #     histSOp = bicgstabl!(p, SO_p, projection.φ, 2, max_mv_products=20, log=true)[2]
        #     hyperviscosityIterationsP = histSOp.iters
        # end

        maxU, maxP = getMaxAbsUP(uvw, new, p)
        RMSdUdt = getDuDt(uvw, Δt, nodeData)
        approximateReferenceVelocity = dot(approximateReferenceVelocityWeights, uvw[1][new])
        
        px = getPressureGradient(p, pIndices)
        approximateFanning = getFanning(approximateReferenceVelocity, px, geometryParameters.inletArea, geometryParameters.surfaceArea)
        fanningRelativeDifference = updateAndGetRelativeDifference!(fanningHistory, approximateFanning, thresholdRelativeDifferenceFanning)
        
        monitors = [Monitor("Timestep"  ,  timestep                     , :int),
                    Monitor("max(|u|)"  ,  maxU                         , :float),
                    Monitor("max(|p|)"  ,  maxP                         , :float),
                    Monitor("BiCG iters", [solver_uvw[1].last_iterations,
                                           solver_uvw[2].last_iterations,
                                           solver_uvw[3].last_iterations,
                                           projectionPoissonIterations] , :int),
                    Monitor("dUdt"      ,  RMSdUdt                      , :exp),
                    Monitor("f"         ,  approximateFanning           , :float),
                    Monitor("Df/f"      ,  fanningRelativeDifference    , :exp)]
        printSolutionMonitors(timestep, monitors)

        converged = fanningHistory.counter > 20
        #=
        if converged
            Re, fanning = getResultsValues(ffSolution, ffBoundaryData, ffParameters,
                                            nodeData, spacePartition, spacingParameters, geometryParameters,
                                            RBFFDparametersField)
            updatePxPhase = abs(Re/ReTarget-1) > 0.5 * percent
            updatePx!(ffParameters, Re, ReTarget)
            fanningHistory.counter = 0
            if !updatePxPhase
                thresholdRelativeDifferenceFanning = thresholdEndRelativeDifferenceFanning
            end
        end
        =#

        #converged = fanningHistory.counter > 50
        diverged = (maxU > 20) || timestep > 2000

        stopComputation = converged || diverged
        saveResults = (timestep % 50 == 0) || stopComputation

        if saveResults && problemParameters.worthSaveResults
            saveFFsolution(ffSolution, ffBoundaryData, resultsFile)
            if problemParameters.writeMATLAB
                writeFFsolutionToMATLAB(ffSolution)
            end
        end
    end

    px = getPressureGradient(p, pIndices)
    Re, fanning = getResultsValues(ffSolution, ffBoundaryData, ffParameters, px,
                                   nodeData, spacePartition, spacingParameters, geometryParameters,
                                   RBFFDparametersField)

    dataFrame = DataFrame(converged         = converged,
                          Ntarget           = Ntarget,
                          ReTarget          = ReTarget,
                          Re                = Re,
                          fanning           = fanning,
                          px                = px)

    CSVFile = getCSVFile(Ntarget, numberOfModules, ReTarget, "uvwp")
    ensureFileCanBeWritten(CSVFile)
    CSV.write(CSVFile, dataFrame)

    return fullGeometry, ffSolution, ffBoundaryData, ffParameters, fanning
end
