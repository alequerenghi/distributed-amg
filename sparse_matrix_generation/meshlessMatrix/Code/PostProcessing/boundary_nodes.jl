function xyz_boundary_nodes_and_normals(node_data, boundary_symbol)
    boundary_node_id = node_data.boundary_dictionary[boundary_symbol]
    xyz_boundary     = node_data.xyz[node_data.is_boundary,:]
    ix               = node_data.boundary_node_id .== boundary_node_id
    return xyz_boundary[ix,:], node_data.boundary_normals[ix,:]
end

function evaluate_∂f∂n(∂, f, γ, n)
    v = ( ∂[1].A_unknown * f + ∂[1].A_known * γ ) .* n[:,1] +
        ( ∂[2].A_unknown * f + ∂[2].A_known * γ ) .* n[:,2] +
        ( ∂[3].A_unknown * f + ∂[3].A_known * γ ) .* n[:,3]
    return v
end
