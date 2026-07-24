using Serialization

getCode(name)     = joinpath("Code", name, name * ".jl")
includeCode(name) = include(getCode(name))

includeCode("Utilities")
includeCode("NodeGenerator")
includeCode("RBFFD")

function main(targetNumberOfNodes::Integer)
    s₀ = 0.016 * 2 .^ (-1)
    N₀ = 168228
    N₀ = 115000
    N₀ = 130000
    # N₀ = 84114 #168228
    referenceMaximumSpacing = s₀ * sqrt(N₀ / targetNumberOfNodes)

    rbffdParameters = RBFFDparameters(P=2)

    global simulationId = "testForAMG"

    geometryParameters = GeometryParameters(12, upstreamChords = 1,
                                            downstreamChords = 4, heightChords = 1)
    refinementParameters = RefinementParameters()
    wallRefinedSpacing = WallRefinedSpacing(referenceMaximumSpacing,
                                            maximumToWallRatio = 5f0,
                                            wallGradingFactor = 7f0,
                                            wallToMinimumRatio = 5f0,
                                            xMinimum = 0.01f0,
                                            edgeGradingFactor = 10f0)

    nodeData = getNodeData(wallRefinedSpacing,
                           geometryParameters,
                           refinementParameters)
    # nodeData = getNodeData(0) # per leggere nodi già salvati
    # saveNodeData(nodeData, 0) # per salvare i nodi
    writeNodeDataToVtuFile("airfoil", nodeData) # per salvare nodi in file direttamente apribile in paraview

    zeroD = BC(:Dirichlet, 0)
    zeroN = BC(:Neumann, 0)
    bcsDictionary = Dict(:inlet       => zeroD,
                         :top         => zeroD,
                         :bottomLeft  => zeroD,
                         :bottomRight => zeroD,
                         :wall        => zeroD,
                         :outlet      => zeroD)

    boundaryData = BoundaryData(nodeData)
    setBCsOnAllBoundary!(boundaryData, nodeData, bcsDictionary)
    ∂ = RBFFD(rbffdParameters, nodeData, boundaryData)

    # Matrice per AMG in forma per colonne CSC
    laplacianMatrixCSCforAMG = ∂[3].A_unknown
    ##println(laplacianMatrixCSCforAMG.n)
    serialize("csc_$(laplacianMatrixCSCforAMG.n).bin", laplacianMatrixCSCforAMG)
end

if abspath(PROGRAM_FILE) == @__FILE__
	n = parse(Int, ARGS[1])
	main(n)
end
