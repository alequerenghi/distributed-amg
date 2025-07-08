if !(@isdefined indexes_D_tree_x)
    const indexes_D_tree_x = Int8[1;-1; 1;-1; 1;-1; 1;-1]
    const indexes_D_tree_y = Int8[1; 1;-1;-1; 1; 1;-1;-1]
    const indexes_D_tree_z = Int8[1; 1; 1; 1;-1;-1;-1;-1]
end

function dithering_nodes_in_leaf_boxes!(OT)
    leaf_list, in_list = octree_leaves_list(OT)
    leaf_list.read_write_ix[2] = 2
    corrected = similar(in_list)
    fill!(in_list  , false)
    fill!(corrected, false)

    x0 = Float32[0;0;0]
    QP_tdata = QueryPointTdata()
    leaf_list.list[1] = query_point(OT, x0, QP_tdata)

    buffer_direction   = Vector{Int64}(undef, 3)
    buffer_neighbors   = Matrix{Int64}(undef, 3, 4)
    buffer_N_neighbors = Vector{Int64}(undef, 3)
    while leaf_list.read_write_ix[1] < leaf_list.read_write_ix[2]
        ix_read                = leaf_list.read_write_ix[1]
        leaf                   = leaf_list.list[ix_read]
        leaf_list.read_write_ix[1] += 1

        N_neighbors = 0
        for direction = 1 : 2 : 5
            neighbor = neighbor_octree(OT, leaf, direction)
            if neighbor ≠ 0
                if OT.pointers_child[neighbor,1] == 0
                      buffer_neighbors[N_neighbors+1, 1] = neighbor
                    buffer_N_neighbors[N_neighbors+1   ] = 1
                    available_nb = ~corrected[neighbor]
                else
                    child_counter = 0
                    for i = 1 : 4
                        child = OT.pointers_child[neighbor, direction_child[direction,i]]
                        if ~corrected[child]
                            child_counter += 1
                            buffer_neighbors[N_neighbors+1, child_counter] = child
                        end
                    end
                    buffer_N_neighbors[N_neighbors+1] = child_counter
                    available_nb = child_counter > 0
                end
                if available_nb
                    N_neighbors += 1
                    buffer_direction[N_neighbors] = direction
                end
            end
        end
        int_nodes = Float32( round(OT.N_nodes_in_box[leaf]) )
        if int_nodes < 0.0f0 ; int_nodes = 0.0f0 ; end
        dithering_err = N_neighbors > 0 ? ( int_nodes - OT.N_nodes_in_box[leaf] ) / N_neighbors : 0.0f0
        OT.N_nodes_in_box[leaf] = int_nodes
        corrected[leaf] = true
        for nb = 1 : N_neighbors
            i_max     = buffer_N_neighbors[nb]
            direction = buffer_direction[nb]
            local_err = dithering_err / i_max
            for i = 1 : i_max
                child = buffer_neighbors[nb, i]
                OT.N_nodes_in_box[child] -= local_err
                if ~in_list[child]
                    leaf_list.list[leaf_list.read_write_ix[2]] = child
                    leaf_list.read_write_ix[2] += 1
                    in_list[child] = true
                end
            end
        end
    end
    return nothing
end

function nodes_in_all_boxes!(OT, ix)
    if OT.pointers_child[ix, 1] ≠ 0
        for i = 1 : 8
            child = OT.pointers_child[ix, i]
            OT.N_nodes_in_box[ix] += nodes_in_all_boxes!(OT, child)
        end
    end
    return OT.N_nodes_in_box[ix]
end

function octree_from_spacing(spacing_parameters, geometry_parameters)
    OT = Octree(256) # inizializzazione
    function k_tree_OT_phase!(cx, cy, cz, box_size, spacing_parameters, geometry_parameters, OT_ix, subdivide_box_flag, single_box_flag)
        distance_gyroid    = getDistance(cx, cy, cz, geometry_parameters)
        spacing            = spacing_function(cx, cy, cz, spacing_parameters, geometry_parameters, distance_gyroid)
        nodes_in_box       = 1.414f0 * ( box_size / spacing ) ^ 3  # ζ = √2 = 1.414
        half_box_size      = .5f0 *      box_size
        quarter_box_size   = .5f0 * half_box_size
        if single_box_flag || ( !subdivide_box_flag && ( box_size < 0.2f0 && nodes_in_box < 8.5f0 ) )
            OT.N_nodes_in_box[OT_ix]   = nodes_in_box
            OT.xyz_box_center[OT_ix,1] = cx
            OT.xyz_box_center[OT_ix,2] = cy
            OT.xyz_box_center[OT_ix,3] = cz
            OT.box_size[OT_ix]         = box_size
        else
            required_length = OT.write_ix[1] + 8
            if length(OT) < required_length
                OT = increase_space_octree(OT)
            end
            for subbox = 1 : 8
                OT_child_ix = OT.write_ix[1]
                OT.pointers_child[OT_ix,subbox] = OT_child_ix
                OT.pointers_parent[OT_child_ix] = OT_ix
                OT.write_ix[1] += 1
            end
            if subdivide_box_flag
                OT.N_nodes_in_box[OT_ix] = 0f0
                single_box_flag    = true
                subdivide_box_flag = false
            end
            for subbox = 1 : 8
                new_cx = cx + indexes_D_tree_x[subbox] * quarter_box_size
                new_cy = cy + indexes_D_tree_y[subbox] * quarter_box_size
                new_cz = cz + indexes_D_tree_z[subbox] * quarter_box_size
                OT_child_ix = OT.pointers_child[OT_ix,subbox]
                k_tree_OT_phase!(new_cx, new_cy, new_cz, half_box_size, spacing_parameters, geometry_parameters, OT_child_ix, subdivide_box_flag, single_box_flag)
            end
        end
        return nothing
    end

    function balance_octree()
        list, in_list = octree_leaves_list(OT)
        while list.read_write_ix[1] < list.read_write_ix[2]
            ix_read                = list.read_write_ix[1]
            leaf                   = list.list[ix_read]
            in_list[leaf]          = false
            list.read_write_ix[1] += 1

            # 6 neighbours
            direction = 1
            split = false
            while direction <= 6 && ~split
                neighbor = neighbor_octree(OT, leaf, direction)
                if neighbor ≠ 0 && OT.pointers_child[neighbor,1] ≠ 0
                    i = 1
                    while i <= 4 && ~split
                        neighbor_child = OT.pointers_child[neighbor,direction_child[direction,i]]
                        if OT.pointers_child[neighbor_child,1] ≠ 0 ; split = true ; end
                        i += 1
                    end
                end
                direction += 1
            end
            if split
                required_length = OT.write_ix[1] + 8
                if length(OT) < required_length
                    #OT = increase_space_ptrs_tri_octree(OT) ?
                    in_list = [ in_list ; in_list ]
                end
                required_length = list.read_write_ix[2] + 14
                if length(list.list) < required_length
                    list = increase_space_list(list)
                end
                k_tree_OT_phase!(OT.xyz_box_center[leaf,1], OT.xyz_box_center[leaf,2], OT.xyz_box_center[leaf,3], OT.box_size[leaf], spacing_parameters, geometry_parameters, leaf, true, false)
                for i = 1 : 8
                    child = OT.pointers_child[leaf,i]
                    list.list[list.read_write_ix[2]] = child
                    in_list[child] = true
                    list.read_write_ix[2] += 1
                end
                for direction = 1 : 6
                    neighbor = neighbor_octree(OT, leaf, direction)
                    if neighbor ≠ 0 && OT.box_size[neighbor] > OT.box_size[leaf] && ~in_list[neighbor]
                        list.list[list.read_write_ix[2]] = neighbor
                        list.read_write_ix[2] += 1
                        in_list[neighbor] = true
                    end
                end
            end
        end
        return nothing
    end

    k_tree_OT_phase!(.5f0, .5f0, .5f0, 1f0, spacing_parameters, geometry_parameters, UInt32(1), false, false)
    #write_num_array_f(OT.xyz_box_center, "xyz_pre.dat");
    balance_octree()
    #write_num_array_f(OT.xyz_box_center, "xyz_post.dat");
    dithering_nodes_in_leaf_boxes!(OT)
    N_tot = nodes_in_all_boxes!(OT, 1) # è intero di partenza
    #@printf("OT length: %d boxes\n", OT.write_ix[1])

    return OT, N_tot
end

function k_tree_coordinate_generator!(node_coords, ix_write_coord, cx, cy, cz, box_size, OT, ix_OT, nodes_in_box)
    half_box_size    = .5f0 *      box_size
    quarter_box_size = .5f0 * half_box_size
    if nodes_in_box < 8.5f0
        int_nodes_in_box = trunc(Int, nodes_in_box + 0.5f0 )
        shift            = trunc(Int, rand(Float32) * (8 - int_nodes_in_box) + 0.5f0 )
        ix_wr            = ix_write_coord[1]
        for ix_new_node = ( 1 + shift ) : ( int_nodes_in_box + shift )
            node_coords[ix_wr,1] = cx + ( indexes_D_tree_x[ix_new_node] + 1.5f0*(rand(Float32)-.5f0) ) * quarter_box_size
            node_coords[ix_wr,2] = cy + ( indexes_D_tree_y[ix_new_node] + 1.5f0*(rand(Float32)-.5f0) ) * quarter_box_size
            node_coords[ix_wr,3] = cz + ( indexes_D_tree_z[ix_new_node] + 1.5f0*(rand(Float32)-.5f0) ) * quarter_box_size
            ix_wr += 1
        end
        ix_write_coord[1] = ix_wr
    else
        child = ix_OT
        non_int_nodes_in_box = nodes_in_box / 8.0f0
        dithering_error = 0.0f0
        for subbox = 1 : 8
            new_cx = cx + indexes_D_tree_x[subbox] * quarter_box_size
            new_cy = cy + indexes_D_tree_y[subbox] * quarter_box_size
            new_cz = cz + indexes_D_tree_z[subbox] * quarter_box_size
            if OT.pointers_child[ix_OT, 1] ≠ 0
                child = OT.pointers_child[ix_OT, subbox]
                nodes_in_box = OT.N_nodes_in_box[child]
            else
                nodes_in_box = Float32( round(non_int_nodes_in_box-dithering_error) )
                dithering_error += nodes_in_box - non_int_nodes_in_box
            end
            k_tree_coordinate_generator!(node_coords, ix_write_coord, new_cx, new_cy, new_cz, half_box_size, OT, child, nodes_in_box)
        end
    end
    return nothing
end

function keep_inside_nodes(nodes, spacing_layer, geometry_parameters, spacing_parameters)
    keep = nodes[:,1] .< 2
    max_inner_distance = 0f0
    for node ∈ eachindex(keep)
        x = nodes[node,1]
        y = nodes[node,2]
        z = nodes[node,3]
        distance_gyroid = getDistance(x, y, z, geometry_parameters)
        node_spacing    = spacing_function(x, y, z, spacing_parameters, geometry_parameters, distance_gyroid)
        thickness       = spacing_layer * node_spacing

        # AGGIUNGERE IF PERIODICO LUNGO X ...
        #delete_x = false
        #if !geometry_parameters.periodic[1]
        #   distance_x = x < 0.5 ? x : 1-x
        #   delete_x   = distance_x < thickness
        #end
        keep[node] = true
        if distance_gyroid < thickness # || delete_x
            keep[node] = false
        end
        if distance_gyroid > thickness
            if distance_gyroid > max_inner_distance
                max_inner_distance = distance_gyroid
            end
        end
    end
    return nodes[keep,:]
end

function k_tree_node_generation(geometry_parameters, spacing_parameters, spacing_layer)
    OT, N_tot = octree_from_spacing(spacing_parameters, geometry_parameters)
    N_xyz = Int( round(N_tot) )
    xyz   = zeros(Float32, N_xyz, 3)
    ix    = [1]
    k_tree_coordinate_generator!(xyz, ix, .5f0, .5f0, .5f0, 1f0, OT, UInt32(1), N_tot)
    xyz = keep_inside_nodes(xyz, spacing_layer, geometry_parameters, spacing_parameters)
    return xyz
end

# function get_spacing_parameters_ref!(spacing_parameters, N_target)
#     N_nodes = 0
#     while N_nodes < N_target
#         scale = 0.87f0
#         spacing_parameters.s_min_max .*= scale
#         N_nodes = octree_from_spacing(spacing_parameters)[2]
#     end
#     return N_nodes
# end
