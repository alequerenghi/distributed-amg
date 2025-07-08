getCode(name)     = joinpath("Code", name, name * ".jl")
includeCode(name) = include(getCode(name))

includeCode("Utilities")
includeCode("SpaceInversion")
includeCode("NodeGenerator")
includeCode("RBFFD")
includeCode("Solution")

include("getPoissonMatrix.jl")
#include("solveU.jl") per Navier-Stokes

# nodesIndex = nodi per singolo modulo
#            = 1 (per   200,000 nodi)
#              2 (per   400,000 nodi)
#              3 (per   800,000 nodi)
#              4 (per 1,600,000 nodi)
nodesIndex = 1 #parse(Int, ARGS[1])

# numberOfModules = quanti moduli ripetuti
numberOfModules = 2 #parse(Int, ARGS[2])

# numero totale di nodi = numero incognite per AMG = (nodi per singolo modulo) x (numberOfModules)

problemParameters = (TPMStype           = 2,
                     Pr                 = 0.71,
                     Re                 = 100,
                     nodesIndex         = nodesIndex,
                     generateNodes      = true,
                     writeMATLAB        = false,
                     zeroInitialization = true,
                     worthSaveResults   = true,
                     numberOfModules    = numberOfModules)

# Matrice sparsa (formato CSC) e vettore RHS da dare in pasto al solver
sparsePoissonMatrixCSC = getPoissonMatrix(problemParameters)                  
numberOfUnknowns = size(sparsePoissonMatrixCSC, 1)
RHS = ones(numberOfUnknowns)
# Matrice sparsa da dare in ingresso al solver AMG (che richiede il formato per righe e non per colonne, e matrice definita positiva)
sparseMatrixForAMG = sparse(-sparsePoissonMatrixCSC')

# Soluzione con solver iterativo e precondizionamento ILU, per eventuale confronto di tempi/memoria
ILU_dropTolerance = 0.0025
ILU_sparsePoissonMatrixCSC, ratio = ILU(sparsePoissonMatrixCSC, ILU_dropTolerance)
solution = bicgstabl(sparsePoissonMatrixCSC, RHS, 2, Pl=ILU_sparsePoissonMatrixCSC, reltol=1e-7, log=false)

# Per Navier-Stokes
#fullGeometry, ffSolution, ffBoundaryData, ffParameters, f = solveU(problemParameters)