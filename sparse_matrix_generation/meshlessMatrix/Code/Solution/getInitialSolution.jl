function getInitialSolutionU!(problemParameters, ffParameters, nodeData, ffBoundaryData, ∂U, ∂φ)
    Ntarget            = getNumberOfNodes(problemParameters.nodesIndex)
    ReTarget           = problemParameters.Re
    zeroInitialization = problemParameters.zeroInitialization

    #=
    if not(zeroInitialization)
        nearestDesignId, nearestPx = getNearestDesignIdAndPx(problemParameters)
        println("Nearest design Id = $(nearestDesignId)")
        ffParameters.px = (ffParameters.px + nearestPx) / 2
        resultsFileRead = getResultsFile(Ntarget, ReTarget, nearestDesignId)
        ffSolution      = getFFsolutionFromFile(resultsFileRead)
    else
        nearestDesignId = designId
    end
    =#

    # ∂p̃/∂n = γ = -pₓ * nₓ (p=p̃+pₓ*x, ∂p/∂n=0)
    #nx = Float64.(nodeData.boundary_normals[:,1])
    #ffBoundaryData.p.γ .= -ffParameters.px * nx
    @printf("ILU φ... ")
    ILU∇²φ, ratio = ILU(∂φ[4].A_unknown, 0.0025)

    #if zeroInitialization
        ffSolution = getFFsolutionViscous(nodeData, ∂U, ∂φ, ILU∇²φ, ffBoundaryData, ffParameters)
    #end
    return ffSolution::FFsolution, ILU∇²φ
end

function getInitialSolutionT(problemParameters, nodeData, geometryParameters, nearestDesignId)
    Ntarget  = getNumberOfNodes(problemParameters.nodesIndex)
    ReTarget = problemParameters.Re
    if problemParameters.zeroInitialization
        θ = getInitialSolution(nodeData, geometryParameters)
        λ = 0.0
    else
        θ, λ = getInitialState(Ntarget, ReTarget, nearestDesignId)
    end
    return θ::Vector{Float64}, λ::Float64
end