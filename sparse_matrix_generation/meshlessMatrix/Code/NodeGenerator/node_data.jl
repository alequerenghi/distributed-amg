struct NodeData
          N_total_nodes::Int64
       N_internal_nodes::Int64
       N_boundary_nodes::Int64
                    xyz::Matrix{Float32}
                spacing::Vector{Float32}
            is_boundary::BitVector
       boundary_node_id::Vector{Int8}
    boundary_dictionary::Dict{Symbol, Int64}
       boundary_normals::Matrix{Float32}
     global2internal_ix::Vector{Int32}
     global2boundary_ix::Vector{Int32}
     internal2global_ix::Vector{Int32}
     boundary2global_ix::Vector{Int32}
    function NodeData(xyz, spacing, is_boundary, boundary_node_id, boundary_dictionary, boundary_normals)
        N_total_nodes    = size(xyz, 1)
        N_boundary_nodes = sum(is_boundary)
        N_internal_nodes = N_total_nodes - N_boundary_nodes

        global2internal_ix = global2subset_ix_from_global_flag(.!is_boundary)
        global2boundary_ix = global2subset_ix_from_global_flag(  is_boundary)
        internal2global_ix = subset2global_ix_from_global_flag(.!is_boundary)
        boundary2global_ix = subset2global_ix_from_global_flag(  is_boundary)
        new(N_total_nodes, N_internal_nodes, N_boundary_nodes,
            xyz, spacing, is_boundary,
            boundary_node_id, boundary_dictionary, boundary_normals,
            global2internal_ix, global2boundary_ix, internal2global_ix, boundary2global_ix)
    end
end

function global2subset_ix_from_global_flag(flag)
    return Int32.( cumsum(flag) )
end

function subset2global_ix_from_global_flag(flag)
    return Int32.( findall(flag) )
end

printNodeDataInfo(nodeData) = @printf("%d nodes:\n%9d internal nodes\n%9d boundary nodes\n", nodeData.N_total_nodes,
                                                                                             nodeData.N_internal_nodes,
                                                                                             nodeData.N_boundary_nodes)