struct SpacePartition_tData
    coords_node   ::Vector{Float32}
    coords_1      ::Vector{Float32}
    coords_2      ::Vector{Float32}
    Δx            ::Vector{Float32}
    Δx_temp       ::Vector{Float32}
    cartesian_ix1 ::Vector{Int32}
    cartesian_ix2 ::Vector{Int32}
    list_neighbors::Vector{Int32}
    list_distances::Vector{Float32}
    list_Δx       ::Matrix{Float32}
    function SpacePartition_tData()
        coords_node    = zeros(Float32, 2)
        coords_1       = zeros(Float32, 2)
        coords_2       = zeros(Float32, 2)
        Δx             = zeros(Float32, 2)
        Δx_temp        = zeros(Float32, 2)
        cartesian_ix1  = zeros(Int32, 2)
        cartesian_ix2  = zeros(Int32, 2)
        list_neighbors = zeros(Int32,   10000)
        list_distances = zeros(Float32, 10000)
        list_Δx        = zeros(Float32, 10000, 2)
        new(coords_node, coords_1, coords_2, Δx, Δx_temp, cartesian_ix1, cartesian_ix2, list_neighbors, list_distances, list_Δx)
    end
end

mutable struct SpacePartition
    minimumAlongDimensions::Vector{Float32}
    maximumAlongDimensions::Vector{Float32}
    inverseCellLength::Float32
    cellSubdivisions::Vector{Int32}
    cell_index::Array{Int32,2}
    temp_cell_index::Array{Int32,2}
    node_id::Vector{Int32}
    cache::Vector{SpacePartition_tData}
    function SpacePartition(nodesCoordinates)
        numberOfNodes      = size(nodesCoordinates, 1)
        numberOfDimensions = size(nodesCoordinates, 2)
        minimumAlongDimensions = minimum(nodesCoordinates, dims=1)[:]
        maximumAlongDimensions = maximum(nodesCoordinates, dims=1)[:]
        domainExtension = maximumAlongDimensions - minimumAlongDimensions
        domainMeasure   = prod( domainExtension )
        cellLength = ( domainMeasure / numberOfNodes ) ^ ( 1 / numberOfDimensions )
        cellSubdivisions = ceil.(Int32, domainExtension / cellLength )
        cellSubdivisionsSize = copy(cellSubdivisions)
        cellSubdivisionsSize[1] += 1

        cell_index      = zeros(Int32, cellSubdivisionsSize...)
        temp_cell_index = copy(cell_index)
        node_id         = zeros(Int32, numberOfNodes)
        numberOfCaches  = (@isdefined nthreads) ? nthreads() : 1
        cache           = [ SpacePartition_tData() for cacheId = 1:numberOfCaches ]
        inverseCellLength = 1 / cellLength
        new(minimumAlongDimensions, maximumAlongDimensions, inverseCellLength, cellSubdivisions, cell_index, temp_cell_index, node_id, cache)
    end
end

function space2cartesian_ix!(cartesian_ix::Vector{Int32}, node_coords::Vector{Float32}, space_partition)
    minCoords         = space_partition.minimumAlongDimensions
    inverseCellLength = space_partition.inverseCellLength
    cellSubdivisions  = space_partition.cellSubdivisions
    l = Int32(1)
    @fastmath @inbounds for dim = 1 : 2
        cartesian_ix[dim] = floor(Int32, (node_coords[dim] - minCoords[dim]) * inverseCellLength ) + l
        if cartesian_ix[dim] < l
            cartesian_ix[dim] = l
        end
        if cartesian_ix[dim] > cellSubdivisions[dim]
            cartesian_ix[dim] = cellSubdivisions[dim]
        end
    end
    return nothing
end

function NNS!(node_coords::Matrix{Float32}, r_hypersphere::Float32, sp::SpacePartition, SP_t::SpacePartition_tData)
    @fastmath @inbounds begin
        for dim = 1 : 2
            SP_t.coords_1[dim] = SP_t.coords_node[dim] - r_hypersphere # da migliorare poi, se nonisotropo
            SP_t.coords_2[dim] = SP_t.coords_node[dim] + r_hypersphere # da migliorare poi, se nonisotropo
        end
        space2cartesian_ix!(SP_t.cartesian_ix1, SP_t.coords_1, sp)
        space2cartesian_ix!(SP_t.cartesian_ix2, SP_t.coords_2, sp)
        ix_neighbor_node = 0
        for j_cell = SP_t.cartesian_ix1[2] : SP_t.cartesian_ix2[2]
            for i_cell = SP_t.cartesian_ix1[1] : SP_t.cartesian_ix2[1]
                #ix1 = sp.cell_index[SP_t.cartesian_ix1[1]  ,j_cell,k_cell]
                #ix2 = sp.cell_index[SP_t.cartesian_ix2[1]+1,j_cell,k_cell] - 1
                # scorro tutte le cellette separatamente anche lungo x
                ix1 = sp.cell_index[i_cell  ,j_cell]
                ix2 = sp.cell_index[i_cell+1,j_cell] - 1
                for ix = ix1 : ix2
                    neighbor_node = sp.node_id[ix]
                    dist_neighbor_node = 0.0f0
                    for dim = 1 : 2
                        SP_t.Δx[dim] = node_coords[neighbor_node,dim] - SP_t.coords_node[dim]
                        dist_neighbor_node += SP_t.Δx[dim]^2
                    end
                    dist_neighbor_node = sqrt(dist_neighbor_node)
                    if dist_neighbor_node < r_hypersphere
                        ix_neighbor_node += 1
                        SP_t.list_neighbors[ix_neighbor_node] = neighbor_node
                        SP_t.list_distances[ix_neighbor_node] = dist_neighbor_node
                        for dim = 1 : 2
                            SP_t.list_Δx[ix_neighbor_node,dim] = SP_t.Δx[dim]
                        end
                    end
                end
            end
        end
    end
    return ix_neighbor_node
end

function space_inversion!(sp::SpacePartition, node_coords::Matrix{Float32})
    minimumAlongDimensions = minimum(node_coords, dims=1)[:]
    sp.minimumAlongDimensions .= minimumAlongDimensions
    maximumAlongDimensions = maximum(node_coords, dims=1)[:]
    domainExtension = maximumAlongDimensions - minimumAlongDimensions
    cellLength = maximum( domainExtension ./ sp.cellSubdivisions )
    sp.inverseCellLength = 1 / cellLength

    N_nodes = size(node_coords, 1)
    fill!(sp.cell_index, 0)

    #@threads for proc = 1 : N_workers
    coords       = zeros(Float32, 2)
    cartesian_ix = zeros(Int32, 2)
    @fastmath @inbounds for node = 1 : N_nodes
        for dim = 1 : 2
            coords[dim] = node_coords[node,dim]
        end
        space2cartesian_ix!(cartesian_ix, coords, sp)
        sp.cell_index[cartesian_ix[1]+1, cartesian_ix[2]] += 1
    end

    sp.cell_index[1,1] = 1
    running_sum = 0
    @fastmath @inbounds for j = 1 : sp.cellSubdivisions[2]
        for i = 1 : sp.cellSubdivisions[1]+1
                running_sum += sp.cell_index[i,j]
                sp.cell_index[i,j] = running_sum
        end
    end
    copyto!(sp.temp_cell_index, sp.cell_index)
    @fastmath @inbounds for node = 1 : N_nodes
        for dim = 1 : 2
            coords[dim] = node_coords[node,dim]
        end
        space2cartesian_ix!(cartesian_ix, coords, sp)
        sp.node_id[sp.temp_cell_index[cartesian_ix[1],cartesian_ix[2]]] = node
        sp.temp_cell_index[cartesian_ix[1],cartesian_ix[2]] += 1
    end
    return nothing
end

function space_partition_node_reordering!(sp::SpacePartition, node_coords::Matrix{Float32})
    N_nodes      = size(node_coords, 1)
    node_coords .= node_coords[sp.node_id,:]
    sp.node_id  .= Int32.(1:N_nodes)
    return nothing
end

function insert_and_order_distances(spCache::SpacePartition_tData, neighbor_node, dist_neighbor_node, N_total_nodes)
    @inbounds begin
        if N_total_nodes==0 || dist_neighbor_node > spCache.list_distances[N_total_nodes]
            ix_new_write = N_total_nodes + 1
            spCache.list_neighbors[ix_new_write] = neighbor_node
            spCache.list_distances[ix_new_write] = dist_neighbor_node
            return nothing
        end
        if dist_neighbor_node < spCache.list_distances[1]
            ix_new_write = 1
        else
            # bisezione
            i1 = 1
            i2 = N_total_nodes
            while i2-i1 > 1
                i_search = ( i1 + i2 ) ÷ 2
                if dist_neighbor_node < spCache.list_distances[i_search]
                    i2 = i_search
                else
                    i1 = i_search
                end
            end
            ix_new_write = i2
        end
        # spostamento e inserimento
        for i = N_total_nodes : -1 : ix_new_write
            spCache.list_distances[i+1] = spCache.list_distances[i]
            spCache.list_neighbors[i+1] = spCache.list_neighbors[i]
        end
        spCache.list_neighbors[ix_new_write] = neighbor_node
        spCache.list_distances[ix_new_write] = dist_neighbor_node
    end
    return nothing 
end

function NNS_ordered!(xy::Matrix{Float32}, radius::Float32, sp::SpacePartition, spCache::SpacePartition_tData, nodesToExclude)
    excludeSomeNodes = !isempty(nodesToExclude) # non mi piace molto
    @inbounds begin
        for dim = 1 : 2
            spCache.coords_1[dim] = spCache.coords_node[dim] - radius
            spCache.coords_2[dim] = spCache.coords_node[dim] + radius
        end
        space2cartesian_ix!(spCache.cartesian_ix1, spCache.coords_1, sp)
        space2cartesian_ix!(spCache.cartesian_ix2, spCache.coords_2, sp)
        ix_neighbor_node = 0
        for j_cell = spCache.cartesian_ix1[2] : spCache.cartesian_ix2[2]
            for i_cell = spCache.cartesian_ix1[1] : spCache.cartesian_ix2[1]
                #ix1 = sp.cell_index[spCache.cartesian_ix1[1]  ,j_cell,k_cell]
                #ix2 = sp.cell_index[spCache.cartesian_ix2[1]+1,j_cell,k_cell] - 1
                ix1 = sp.cell_index[i_cell  ,j_cell]
                ix2 = sp.cell_index[i_cell+1,j_cell] - 1
                for ix = ix1 : ix2
                    neighbor_node = sp.node_id[ix]
                    dist_neighbor_node = 0.0f0
                    for dim = 1 : 2
                        spCache.Δx[dim]  = xy[neighbor_node,dim] - spCache.coords_node[dim]
                        dist_neighbor_node += spCache.Δx[dim]^2
                    end
                    dist_neighbor_node = sqrt(dist_neighbor_node)
                    insert = false
                    if dist_neighbor_node < radius
                        insert = true
                        if excludeSomeNodes
                            if nodesToExclude[neighbor_node]
                                insert = false
                            end
                        end
                    end
                    if insert
                        insert_and_order_distances(spCache, neighbor_node, dist_neighbor_node, ix_neighbor_node)
                        ix_neighbor_node += 1
                    end
                end
            end
        end
    end
    return ix_neighbor_node
end

# Nuove funzioni per interpolazione spaziatura "adattativa" 2D (Cahn-Hilliard)
function setSpacePartitionCacheCenter!(spacePartitionCache, x, y)
    spacePartitionCache.coords_node[1] = x
    spacePartitionCache.coords_node[2] = y
    return nothing
end
function updateNNearestNeighbors!(x, y, numberOfTargetNeighbors, xy, radius, spacePartition, spacePartitionCache; nodesToExclude=BitVector(undef, 0))
    setSpacePartitionCacheCenter!(spacePartitionCache, x, y)
    numberOfFoundNeighbors = 0
    while numberOfFoundNeighbors < numberOfTargetNeighbors
        numberOfFoundNeighbors = NNS_ordered!(xy, radius, spacePartition, spacePartitionCache, nodesToExclude)
        if numberOfFoundNeighbors == 0
            radius *= 2
        else
            radius *= Float32( sqrt( numberOfTargetNeighbors / numberOfFoundNeighbors ) )
        end
    end
    return numberOfFoundNeighbors
end
function getCellSpaceInversionInitialRadius(spacePartition)
    radius = Float32( 0.5 / spacePartition.inverseCellLength )
    return radius
end
get2DRadiusMultiplier(n) = Float32( 0.525 * sqrt( n ) ) 