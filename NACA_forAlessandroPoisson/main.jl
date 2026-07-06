using Serialization

getCode(name)     = joinpath("Code", name, name * ".jl")
includeCode(name) = include(getCode(name))

nodeId = 1 # intero: 1 = pochi nodi, di più = più nodi

includeCode("Utilities")
includeCode("NodeGenerator")
includeCode("RBFFD")

referenceMaximumSpacings = 0.016 * 2 .^ (-(0:nodeId)/2)
referenceMaximumSpacing = referenceMaximumSpacings[nodeId]

rbffdParameters = RBFFDparameters(P=5)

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
println(laplacianMatrixCSCforAMG.n)
serialize("csc_$(laplacianMatrixCSCforAMG.n).bin", laplacianMatrixCSCforAMG)
