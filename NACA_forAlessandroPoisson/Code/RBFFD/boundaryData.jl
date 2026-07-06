function getBCcoefficients(BCtype::Symbol)
    BCs = Dict(:Dirichlet => (α=1, β=0),
               :Neumann   => (α=0, β=1))
    return BCs[BCtype]
end

mutable struct BC
    α # can be a constant or a function γ(x,y,z)
    β # =
    γ # =
end
function BC(BCtype::Symbol, γ)
    BCcoefficients = getBCcoefficients(BCtype)
    return BC(BCcoefficients.α, BCcoefficients.β, γ)
end
evaluate_BC_field(input, x, y) = isa(input, Number) ? input : input(x,y)
is_Dirichlet(thisBC::BC) = evaluate_BC_field(thisBC.β, 0,0)==0

struct BoundaryData
    α::Vector{Float64}
    β::Vector{Float64}
    γ::Vector{Float64}
    function BoundaryData(nodeData)
        N_boundary_nodes = nodeData.N_boundary_nodes
        α =  ones(N_boundary_nodes) # inizializzazioni con Dirichlet BC omogenee
        β = zeros(N_boundary_nodes)
        γ = zeros(N_boundary_nodes)
        new(α, β, γ)
    end
end
# Creazione da simbolo BC_type, α β costanti
function BoundaryData(nodeData, BC_type::Symbol)
    boundaryData    = BoundaryData(nodeData)
    coeff            = getBCcoefficients(BC_type)
    boundaryData.α .= coeff.α # costanti
    boundaryData.β .= coeff.β # costanti
    return boundaryData
end
 
# Singolo campo scalare
function setBCsOnSingleBoundaryPatch!(boundaryData::BoundaryData, nodeData::NodeData, boundarySymbol::Symbol, thisBC::BC)
    boundary_node_id = nodeData.boundary_dictionary[boundarySymbol]
    for boundary_node = 1 : nodeData.N_boundary_nodes
        if nodeData.boundary_node_id[boundary_node] == boundary_node_id
            node = nodeData.boundary2global_ix[boundary_node]
            x = Float64( nodeData.xy[node,1] )
            y = Float64( nodeData.xy[node,2] )
            boundaryData.α[boundary_node] = evaluate_BC_field(thisBC.α, x,y)
            boundaryData.β[boundary_node] = evaluate_BC_field(thisBC.β, x,y)
            boundaryData.γ[boundary_node] = evaluate_BC_field(thisBC.γ, x,y)
        end
    end
    return nothing
end

# Per boundaryData generico (scalare, FF_boundaryData...)
function setBCsOnAllBoundary!(boundaryData::BoundaryData, nodeData::NodeData, bcsDictionary::Dict)
    for boundarySymbol ∈ keys(bcsDictionary)
        thisBC = bcsDictionary[boundarySymbol]
        setBCsOnSingleBoundaryPatch!(boundaryData, nodeData, boundarySymbol, thisBC)
    end
    return nothing
end