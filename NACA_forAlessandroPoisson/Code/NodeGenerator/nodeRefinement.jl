struct RefinementParameters
          n_iterations::Int64
           n_neighbors::Float32
            multiplier::Float32
    denominator_factor::Float32
      projection_layer::Float32
    function RefinementParameters(; n_iterations = 100, n_neighbors = 19, multiplier = 0.09, denominator_factor = 0.15, projection_layer = 0.5)
        return new(n_iterations, n_neighbors, multiplier, denominator_factor, projection_layer)
    end
end

function nondimensionalRepelForce(d::Float32, refinementParameters::RefinementParameters)
    d = d^2 + refinementParameters.denominator_factor
    return 1f0 / d^2
end

function updateFixedNodes!(isMovable::BitVector, xyMatrix::Matrix, spacePartition::SpacePartition, spacingObject)
    fixedPoints = [[0f0,0f0], [1f0,0f0]]
    spacePartitionCache = spacePartition.cache[1]
    radius = getMinimumSpacing(spacingObject)
    for pointIndex = eachindex(fixedPoints)
        thisPoint = fixedPoints[pointIndex]
        updateNNearestNeighbors!(thisPoint[1], thisPoint[2], 1, xyMatrix, radius, spacePartition, spacePartitionCache)
        globalIndex = spacePartitionCache.list_neighbors[1]
        xyMatrix[globalIndex, :] .= thisPoint
        isMovable[globalIndex] = false
    end
    return nothing
end

function getNodesAfterRefinement!(xyMatrix, spacingObject, geometryParameters, refinementParameters)
#    print("Refinement: ")

    numberOfNodes  = size(xyMatrix, 1)
    spacePartition = SpacePartition(xyMatrix)
    space_inversion!(spacePartition, xyMatrix)
    space_partition_node_reordering!(spacePartition, xyMatrix)

    spacingOnAllNodes = zeros(Float32, numberOfNodes)
    isBoundary =      BitVector(undef, numberOfNodes)
    boundaryNodeId =    zeros(Int8   , numberOfNodes)
    boundaryNormals =   zeros(Float32, numberOfNodes, 2)

    for globalIx = eachindex(spacingOnAllNodes)
        x = xyMatrix[globalIx, 1]
        y = xyMatrix[globalIx, 2]
        spacingOnAllNodes[globalIx] = getBSpacing(x, y, spacingObject, geometryParameters)
    end

    # Nodi vincolati
    isMovable = BitVector(undef, numberOfNodes)
    isMovable .= true
    updateFixedNodes!(isMovable, xyMatrix, spacePartition, spacingObject)

    radiusMultiplier = get2DRadiusMultiplier(refinementParameters.n_neighbors)
    N_threads    = nthreads()
    n_iterations = refinementParameters.n_iterations
    for refinement_iteration = 1 : n_iterations
        @threads for proc = 1 : N_threads
            repelForce          = zeros(Float32, 2)
            spacePartitionCache = spacePartition.cache[proc]

            chunk_ix1, chunk_ix2 = vector_chunk_ix(numberOfNodes, N_threads, proc)
            @inbounds for node = chunk_ix1 : chunk_ix2
                spacingAtThisNode = spacingOnAllNodes[node]
                repelForce .= 0
                radius = radiusMultiplier * spacingAtThisNode
                setSpacePartitionCacheCenter!(spacePartitionCache, xyMatrix[node,1], xyMatrix[node,2])
                N_neighbors_eff = NNS!(xyMatrix, radius, spacePartition, spacePartitionCache)

                minimumNeighborDistance = 1f6
                coincidentNodes = false
                for ix_neighbor_node = 1 : N_neighbors_eff
                    neighborGlobalIx = spacePartitionCache.list_neighbors[ix_neighbor_node]
                    if neighborGlobalIx ≠ node
                        neighborDistance = spacePartitionCache.list_distances[ix_neighbor_node]
                        neighbor_node_spacing = spacingOnAllNodes[neighborGlobalIx]
                        force = nondimensionalRepelForce( neighborDistance / neighbor_node_spacing, refinementParameters) / neighborDistance
                        if neighborDistance > 1f-6
                            if neighborDistance < minimumNeighborDistance
                                minimumNeighborDistance = neighborDistance
                            end
                            for dim = 1 : 2
                                repelForce[dim] += force * spacePartitionCache.list_Δx[ix_neighbor_node,dim]
                            end
                        else
                            coincidentNodes = true
                        end
                    end
                end
                dimensionalMultiplier = refinementParameters.multiplier * minimumNeighborDistance # spacingAtThisNode #
                repelForce .*= dimensionalMultiplier

                if isMovable[node]
                    for dim = 1 : 2
                        xyMatrix[node,dim] -= coincidentNodes ? (rand(Float32)-.5f0)*spacingAtThisNode : repelForce[dim]
                    end
                end
                layerDistance = refinementParameters.projection_layer * spacingAtThisNode
                isBoundary[node] = updateNodeProperties!(node, xyMatrix, boundaryNodeId, boundaryNormals, layerDistance, geometryParameters, proc)
                spacingOnAllNodes[node] = getBSpacing(xyMatrix[node, 1], xyMatrix[node, 2], spacingObject, geometryParameters, cacheId=proc)
            end 
        end
        space_inversion!(spacePartition, xyMatrix)
        progressBar(refinement_iteration, n_iterations)
    end
    
    boundaryNodeId  = boundaryNodeId[isBoundary]
    boundaryNormals = boundaryNormals[isBoundary,:]
    boundary_dictionary = Dict(:inlet       => 1,
                               :outlet      => 2,
                               :bottomLeft  => 3,
                               :bottomRight => 4,
                               :top         => 5,
                               :wall        => 6)
                               
    nodeData = NodeData(xyMatrix, spacingOnAllNodes, isBoundary, boundaryNodeId, boundary_dictionary, boundaryNormals, spacePartition)
    updateDistanceToClosestWall!(nodeData, geometryParameters)

#    println("> done.")
    return nodeData
end

function getNodeData(spacingObject, geometryParameters, refinementParameters)
    xyMatrix = getQuadTreeGeneratedNodes(spacingObject, geometryParameters)
    nodeData = getNodesAfterRefinement!(xyMatrix, spacingObject, geometryParameters, refinementParameters)
    return nodeData
end
