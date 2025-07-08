using LinearAlgebra
using SparseArrays
using IterativeSolvers, IncompleteLU

include( "boundary_data.jl" )
include( "polynomial.jl" )
include( "RBF_FD_parameters.jl" )
include( "NNS_ordered.jl" )
include( "matrix_decompositions.jl" )
include( "sparse_operators.jl" )
include( "sparse_operations.jl" )
include( "RBF_FD_stencil.jl" )

include( "RBF_FD_stencil_boundaryLapl.jl" )

include( "reducedPoisson.jl" )
include( "interpolationOnSectionsDeformation.jl")
include( "RBF_FD_bulk.jl" )

include( "LaplaceDeformation.jl" )

#include( "check_RBFFD_operator.jl" )
