function insert_and_order_distances(SP_t::SpacePartition_tData, neighbor_node, dist_neighbor_node, isBoundary, N_total_nodes)
    @fastmath @inbounds begin
        if N_total_nodes==0 || dist_neighbor_node > SP_t.list_distances[N_total_nodes]
            ix_new_write = N_total_nodes + 1
            SP_t.list_neighbors[ix_new_write] = neighbor_node
            SP_t.list_distances[ix_new_write] = dist_neighbor_node
            SP_t.listIsBoundary[ix_new_write] = isBoundary
            # eventualmente poi SP_t.Δx = ...
            return nothing
        end
        if dist_neighbor_node < SP_t.list_distances[1]
            ix_new_write = 1
        else
            # bisezione
            i1 = 1
            i2 = N_total_nodes
            while i2-i1 > 1
                i_search = ( i1 + i2 ) ÷ 2
                if dist_neighbor_node < SP_t.list_distances[i_search]
                    i2 = i_search
                else
                    i1 = i_search
                end
            end
            ix_new_write = i2
        end
        # spostamento e inserimento
        for i = N_total_nodes : -1 : ix_new_write
            SP_t.list_distances[i+1] = SP_t.list_distances[i]
            SP_t.list_neighbors[i+1] = SP_t.list_neighbors[i]
            SP_t.listIsBoundary[i+1] = SP_t.listIsBoundary[i]
        end
        SP_t.list_neighbors[ix_new_write] = neighbor_node
        SP_t.list_distances[ix_new_write] = dist_neighbor_node
        SP_t.listIsBoundary[ix_new_write] = isBoundary
    end #questo end cosa fa?
    return nothing 
end

function NNS_ordered!(node_data::NodeData, r_hypersphere::Float32, sp::SpacePartition, SP_t::SpacePartition_tData)
    periodic = sp.periodic
    @fastmath @inbounds begin
        for dim = 1 : 3
            SP_t.coords_1[dim] = SP_t.coords_node[dim] - r_hypersphere # da migliorare poi
            SP_t.coords_2[dim] = SP_t.coords_node[dim] + r_hypersphere # da migliorare poi
        end
        space2cartesian_ix!(SP_t.cartesian_ix1, SP_t.coords_1, sp)
        space2cartesian_ix!(SP_t.cartesian_ix2, SP_t.coords_2, sp)
        ix_neighbor_node = 0
        boundaryNodes = 0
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
                        dist_neighbor_node = 0.0f0
                        for dim = 1 : 3
                            SP_t.Δx[dim]  = node_data.xyz[neighbor_node,dim] - SP_t.coords_node[dim]
                            if periodic[dim]
                                if SP_t.Δx[dim] > 0.75
                                    SP_t.Δx[dim] -= 1
                                elseif SP_t.Δx[dim] < -0.75
                                    SP_t.Δx[dim] += 1
                                end
                            end
                            dist_neighbor_node += SP_t.Δx[dim]^2
                        end
                        dist_neighbor_node = sqrt(dist_neighbor_node)
                        if dist_neighbor_node < r_hypersphere
                            isBoundary = node_data.is_boundary[neighbor_node]
                            insert_and_order_distances(SP_t, neighbor_node, dist_neighbor_node, isBoundary, ix_neighbor_node)
                            ix_neighbor_node += 1
                            if isBoundary
                                boundaryNodes += 1
                            end
                        end
                    end
                end
            end
        end
    end
    return ix_neighbor_node, boundaryNodes
end

function NNS_ordered_boundaryLapl!(node_data::NodeData, r_hypersphere::Float32, sp::SpacePartition, SP_t::SpacePartition_tData)
    periodic = sp.periodic
    @fastmath @inbounds begin
        for dim = 1 : 3
            SP_t.coords_1[dim] = SP_t.coords_node[dim] - r_hypersphere # da migliorare poi
            SP_t.coords_2[dim] = SP_t.coords_node[dim] + r_hypersphere # da migliorare poi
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
                        if node_data.is_boundary[neighbor_node]
                            dist_neighbor_node = 0.0f0
                            for dim = 1 : 3
                                SP_t.Δx[dim]  = node_data.xyz[neighbor_node,dim] - SP_t.coords_node[dim]
                                if periodic[dim]
                                    if SP_t.Δx[dim] > 0.75
                                        SP_t.Δx[dim] -= 1
                                    elseif SP_t.Δx[dim] < -0.75
                                        SP_t.Δx[dim] += 1
                                    end
                                end
                                dist_neighbor_node += SP_t.Δx[dim]^2
                            end
                            dist_neighbor_node = sqrt(dist_neighbor_node)
                            if dist_neighbor_node < r_hypersphere
                                isBoundary = true
                                insert_and_order_distances(SP_t, neighbor_node, dist_neighbor_node, isBoundary, ix_neighbor_node)
                                ix_neighbor_node += 1
                            end
                        end
                    end
                end
            end
        end
    end
    return ix_neighbor_node
end