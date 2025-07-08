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
    listIsBoundary::BitVector
    function SpacePartition_tData()
        maxNeighbors   = 10000
        coords_node    = zeros(Float32, 3)
        coords_1       = zeros(Float32, 3)
        coords_2       = zeros(Float32, 3)
        Δx             = zeros(Float32, 3)
        Δx_temp        = zeros(Float32, 3)
        cartesian_ix1  = zeros(Int32, 3)
        cartesian_ix2  = zeros(Int32, 3)
        list_neighbors = zeros(Int32,   maxNeighbors)
        list_distances = zeros(Float32, maxNeighbors)
        list_Δx        = zeros(Float32, maxNeighbors, 3)
        listIsBoundary = BitVector(undef, maxNeighbors)
        new(coords_node, coords_1, coords_2, Δx, Δx_temp, cartesian_ix1, cartesian_ix2, list_neighbors, list_distances, list_Δx, listIsBoundary)
    end
end

struct SpacePartition
    cell_subdivisions::Vector{Int32}
    cell_index       ::Array{Int32,3}
    temp_cell_index  ::Array{Int32,3}
    node_id          ::Vector{Int32}
    periodic         ::Vector{Bool}
    function SpacePartition(Nx, Ny, Nz, N_nodes; periodic)
        cell_subdivisions = [ Nx ; Ny ; Nz ]
        cell_subdivisions = [ cell_subdivisions ; Ny ] # maximum(cell_subdivisions) -> Ny (oppure Nz)
        cell_index        = zeros(Int32, Nx+1, Ny, Nz)
        temp_cell_index   = zeros(Int32, Nx+1, Ny, Nz)
        node_id           = zeros(Int32, N_nodes)
        new(cell_subdivisions, cell_index, temp_cell_index, node_id, periodic)
    end
end

function space2cartesian_ix!(cartesian_ix::Vector{Int32}, node_coords::Vector{Float32}, space_partition; limit=false)
    cell_subdivisions = space_partition.cell_subdivisions
    referenceN = cell_subdivisions[4]
    periodic   = space_partition.periodic
    @fastmath @inbounds for dim = 1 : 3
        cartesian_ix[dim] = floor(Int32, node_coords[dim] * referenceN ) + 1 # corretto da trunc() che attorno a 0 non troncava come voluto
        # Only if non-periodic, the index must be limited (below or above)
        if limit || !periodic[dim]
            if cartesian_ix[dim] < 1
                cartesian_ix[dim] = 1
            end
            if cartesian_ix[dim] > cell_subdivisions[dim]
                cartesian_ix[dim] = cell_subdivisions[dim]
            end
        end
    end
    return nothing
end

function periodic_index(index_in, dim, space_partition)
    Ndim = space_partition.cell_subdivisions[dim]
    if index_in < 1
        index_in += Ndim
    elseif index_in > Ndim
        index_in -= Ndim
    end
    return index_in
end

function NNS!(node_coords::Matrix{Float32}, r_hypersphere::Float32, sp::SpacePartition, SP_t::SpacePartition_tData)
    periodic = sp.periodic
    @fastmath @inbounds begin
        for dim = 1 : 3
            SP_t.coords_1[dim] = SP_t.coords_node[dim] - r_hypersphere # da migliorare poi, se nonisotropo
            SP_t.coords_2[dim] = SP_t.coords_node[dim] + r_hypersphere # da migliorare poi, se nonisotropo
        end
        space2cartesian_ix!(SP_t.cartesian_ix1, SP_t.coords_1, sp)
        space2cartesian_ix!(SP_t.cartesian_ix2, SP_t.coords_2, sp)
        ix_neighbor_node = 0
        for k_cell_out = SP_t.cartesian_ix1[3] : SP_t.cartesian_ix2[3]
            k_cell = periodic[3] ? periodic_index(k_cell_out, 3, sp) : k_cell_out
            for j_cell_out = SP_t.cartesian_ix1[2] : SP_t.cartesian_ix2[2]
                j_cell = periodic[2] ? periodic_index(j_cell_out, 2, sp) : j_cell_out
                for i_cell_out = SP_t.cartesian_ix1[1] : SP_t.cartesian_ix2[1]
                    i_cell = periodic[1] ? periodic_index(i_cell_out, 1, sp) : i_cell_out
                    #ix1 = sp.cell_index[SP_t.cartesian_ix1[1]  ,j_cell,k_cell]
                    #ix2 = sp.cell_index[SP_t.cartesian_ix2[1]+1,j_cell,k_cell] - 1
                    # scorro tutte le cellette separatamente anche lungo x
                    ix1 = sp.cell_index[i_cell  ,j_cell,k_cell]
                    ix2 = sp.cell_index[i_cell+1,j_cell,k_cell] - 1
                    for ix = ix1 : ix2
                        neighbor_node = sp.node_id[ix]
                        for dim = 1 : 3
                            SP_t.Δx[dim]  = node_coords[neighbor_node,dim] - SP_t.coords_node[dim]
                            if periodic[dim]
                                if SP_t.Δx[dim] > 0.75
                                    SP_t.Δx[dim] -= 1
                                elseif SP_t.Δx[dim] < -0.75
                                    SP_t.Δx[dim] += 1
                                end
                            end
                        end
                        # sommo (k_spacing-1) volte la compoente ni
                        dist_neighbor_node = 0f0
                        for dim = 1 : 3
                            dist_neighbor_node += SP_t.Δx[dim]^2
                        end
                        dist_neighbor_node = sqrt(dist_neighbor_node)
                        if dist_neighbor_node < r_hypersphere
                            ix_neighbor_node += 1
                            SP_t.list_neighbors[ix_neighbor_node] = neighbor_node
                            SP_t.list_distances[ix_neighbor_node] = dist_neighbor_node
                            for dim = 1 : 3
                                SP_t.list_Δx[ix_neighbor_node,dim] = SP_t.Δx[dim]
                            end
                        end
                    end
                end
            end
        end
    end
    return ix_neighbor_node
end

function space_inversion!(sp::SpacePartition, node_coords::Matrix{Float32})
    N_nodes = size(node_coords, 1)
    fill!(sp.cell_index, 0)

    #@threads for proc = 1 : N_workers
    coords       = zeros(Float32, 3)
    cartesian_ix = zeros(Int32, 3)
    @fastmath @inbounds for node = 1 : N_nodes
        for dim = 1 : 3
            coords[dim] = node_coords[node,dim]
        end
        space2cartesian_ix!(cartesian_ix, coords, sp, limit=true)
        sp.cell_index[cartesian_ix[1]+1, cartesian_ix[2], cartesian_ix[3]] += 1
    end

    sp.cell_index[1,1,1] = 1
    running_sum = 0
    @fastmath @inbounds for k = 1 : sp.cell_subdivisions[3]
        for j = 1 : sp.cell_subdivisions[2]
            for i = 1 : sp.cell_subdivisions[1]+1
                running_sum += sp.cell_index[i,j,k]
                sp.cell_index[i,j,k] = running_sum
            end
        end
    end
    copyto!(sp.temp_cell_index, sp.cell_index)
    @fastmath @inbounds for node = 1 : N_nodes
        for dim = 1 : 3
            coords[dim] = node_coords[node,dim]
        end
        space2cartesian_ix!(cartesian_ix, coords, sp, limit=true)
        sp.node_id[sp.temp_cell_index[cartesian_ix[1],cartesian_ix[2],cartesian_ix[3]]] = node
        sp.temp_cell_index[cartesian_ix[1],cartesian_ix[2],cartesian_ix[3]] += 1
    end
    return nothing
end

function space_partition_node_reordering!(sp::SpacePartition, node_coords::Matrix{Float32})
    N_nodes      = size(node_coords, 1)
    node_coords .= node_coords[sp.node_id,:]
    sp.node_id  .= Int32.(1:N_nodes)
    return nothing
end
# space_partition.node_id : new_glob -> old_glob
#old2new_globals = zeros(Int32,N_glob)
#old2new_globals[space_partition.node_id] .= Int32.(1:N_glob)
