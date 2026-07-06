struct NodeData
          N_total_nodes::Int64
       N_internal_nodes::Int64
       N_boundary_nodes::Int64
                    xy::Matrix{Float32}
                spacing::Vector{Float32}
            is_boundary::BitVector
       boundary_node_id::Vector{Int8}
    boundary_dictionary::Dict{Symbol, Int64}
       boundary_normals::Matrix{Float32}
     global2internal_ix::Vector{Int32}
     global2boundary_ix::Vector{Int32}
     internal2global_ix::Vector{Int32}
     boundary2global_ix::Vector{Int32}
         spacePartition::SpacePartition
    integralWeights::Vector{Float32}
    distanceToClosestWall::Vector{Float32}
    function NodeData(xy, spacing, is_boundary, boundary_node_id, boundary_dictionary, boundary_normals, spacePartition)
        N_total_nodes    = size(xy, 1)
        N_boundary_nodes = sum(is_boundary)
        N_internal_nodes = N_total_nodes - N_boundary_nodes

        global2internal_ix = global2subset_ix_from_global_flag(.!is_boundary)
        global2boundary_ix = global2subset_ix_from_global_flag(  is_boundary)
        internal2global_ix = subset2global_ix_from_global_flag(.!is_boundary)
        boundary2global_ix = subset2global_ix_from_global_flag(  is_boundary)
        D = size(xy, 2)
        integralWeights = spacing[.!is_boundary] .^ D
        distanceToClosestWall = zeros(Float32, N_internal_nodes)
        return new(N_total_nodes, N_internal_nodes, N_boundary_nodes,
                   xy, spacing, is_boundary,
                   boundary_node_id, boundary_dictionary, boundary_normals,
                   global2internal_ix, global2boundary_ix, internal2global_ix, boundary2global_ix, spacePartition, integralWeights,
                   distanceToClosestWall)
    end
end
dimensionIterator(nodeData::NodeData) = axes(nodeData.xy, 2)

global2subset_ix_from_global_flag(flag) = Int32.( cumsum(flag) )
subset2global_ix_from_global_flag(flag) = Int32.( findall(flag) )

function getRMS(valuesOnInternalNodes::Vector, nodeData::NodeData)
    RMS = 0.0
    sumWeights = 0.0
    for i = eachindex(valuesOnInternalNodes)
        squaredValue = valuesOnInternalNodes[i]^2
        weight = nodeData.integralWeights[i]
        RMS += squaredValue * weight
        sumWeights += weight
    end
    return sqrt(RMS / sumWeights)
end