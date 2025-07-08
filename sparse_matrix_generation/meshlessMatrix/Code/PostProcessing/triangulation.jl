struct BoundaryTriangulationBuild
       E::Matrix{Int32}
       I::Matrix{Int32}
    ix_E::Vector{Int32}
end
function BoundaryTriangulationBuild(node_data, boundary_node_id)
    N_nodes = sum(node_data.boundary_node_id .== boundary_node_id)
    N_edges = 3 * N_nodes                           # rough estimate, poi eventualmente raddoppiare
    E    = zeros(Int32, 4, N_edges)                 # [node_i, node_j, node_in, active]
    I    = zeros(Int32, 2, node_data.N_total_nodes) # [ix_edge1 ix_edge2]
    ix_E =  ones(Int32, 2)                          # [ start end ]
    return BoundaryTriangulationBuild(E, I, ix_E), N_nodes
end
function double_space_E_BoundaryTriangulationBuild(BT)
    return BoundaryTriangulationBuild([BT.E BT.E], BT.I, BT.ix_E)
end

function insert_edge!(BT::BoundaryTriangulationBuild, old_edge, node_i, node_j, node_in)
    BT.ix_E[2]      += 1
    new_edge         = BT.ix_E[2]
    BT.E[1,new_edge] = node_i
    BT.E[2,new_edge] = node_j
    BT.E[3,new_edge] = node_in
    BT.E[4,new_edge] = 1 # active
    BT.E[4,old_edge] = 0 # inactive
    return new_edge
end

function substitute_edge!(BT::BoundaryTriangulationBuild, node, old_edge, new_edge)
    ix_I = BT.I[1,node]==old_edge ? 1 : 2
    BT.I[ix_I,node] = new_edge
    return nothing
end

function insert_edge_at_existing_node!(BT::BoundaryTriangulationBuild, old_edge, existing_node, new_node, third_node)
    new_edge = insert_edge!(BT, old_edge, existing_node, new_node, third_node)
    substitute_edge!(BT, existing_node, old_edge, new_edge)
    return new_edge
end

function edge_between_nodes(BT::BoundaryTriangulationBuild, known_node, new_node, known_edge)
    other_edge = BT.I[1,known_node]
    if other_edge == known_edge
        other_edge = BT.I[2,known_node]
    end
    other_node = BT.E[1,other_edge]
    if other_node == known_node
        other_node = BT.E[2,other_edge]
    end
    return other_node==new_node ? other_edge : zero(other_edge)
end

function keep_candidates!(N, node_ij, node_in, node_data, boundary_node_id, BT, SP_temp, ortho_v, length_ortho_v, discard_dot_condition)
    N_out = 0
    for i = 1:N
        node = SP_temp.list_neighbors[i]
        if node≠node_ij[1] && node≠node_ij[2] && node≠node_in # ≠ node_i, node_j, node_in
            if node_data.is_boundary[node] # a boundary node
                boundary_node = node_data.global2boundary_ix[node]
                if node_data.boundary_node_id[boundary_node] == boundary_node_id # on the same boundary
                    if BT.I[1,node] ≥ 0 # available = not inside yet (initial=0, on front>0, inside=-1)
                        for dim = 1:3
                            SP_temp.Δx[dim] = SP_temp.list_Δx[i,dim]
                        end
                        if discard_dot_condition || -dot3(SP_temp.Δx, ortho_v) > length_ortho_v/10 # on the other side wrt node_in
                            N_out += 1
                            SP_temp.list_neighbors[N_out] = node
                            SP_temp.list_distances[N_out] = SP_temp.list_distances[i]
                        end
                    end
                end
            end
        end
    end
    return N_out
end

function next_node(node_ij, node_in, node_data, space_partition, boundary_node_id, BT, λ::Float32, SP_temp_ij, N_ij, ortho_v, length_ortho_v, discard_dot_condition)
    k_spacing_at_node = 1f0 # cambiare solo se non isotropic direction non è ortogonale a boundary, es bordi inlet
    for k = 1:2
        node = node_ij[k]
        for dim = 1:3
            SP_temp_ij[k].coords_node[dim] = node_data.xyz[node,dim]
        end
        r = λ * node_data.spacing[node]
        N = NNS!(node_data.xyz, r, k_spacing_at_node, space_partition, SP_temp_ij[k])
        N_ij[k] = keep_candidates!(N, node_ij, node_in, node_data, boundary_node_id, BT, SP_temp_ij[k], ortho_v, length_ortho_v, discard_dot_condition)
    end
    min_squared_distances_ij = 1f10
    out_node = zero(SP_temp_ij[1].list_neighbors[1])
    for nb1 = 1:N_ij[1] # scorro i nodi della lista relativa a node_i, 1
        node_list_1          = SP_temp_ij[1].list_neighbors[nb1]
        squared_distances_ij = SP_temp_ij[1].list_distances[nb1]^2
        nb2 = 1
        exist_in_list_2 = false
        while !exist_in_list_2 && nb2 ≤ N_ij[2]
            node_list_2 = SP_temp_ij[2].list_neighbors[nb2]
            if node_list_2 == node_list_1
                exist_in_list_2 = true
                squared_distances_ij += SP_temp_ij[2].list_distances[nb2]^2
                if BT.I[1,node_list_2] ≥ 0 # postpone later adding nodes already on front
                    squared_distances_ij *= 2 # aggiunto RIVEDERE!!!!!!!!!!!!!!!!!
                end
                if squared_distances_ij < min_squared_distances_ij
                    min_squared_distances_ij = squared_distances_ij
                    out_node = node_list_1
                end
            end
            nb2 += 1
        end
    end
    return out_node
end

function ortho_vector!(ortho_v, node_i, node_j, node_in, node_data, temp_Δx)
    for dim = 1:3
        temp_Δx[dim] = node_data.xyz[node_j ,dim] - node_data.xyz[node_i,dim] # j-i
        ortho_v[dim] = node_data.xyz[node_in,dim] - node_data.xyz[node_i,dim] # P-i
    end
    λ = dot3(temp_Δx, ortho_v) / dot3(temp_Δx, temp_Δx)
    for dim = 1:3
        ortho_v[dim] -= λ*temp_Δx[dim]
    end
    length_ortho_v = norm3(ortho_v)
    ortho_v ./= length_ortho_v
    return length_ortho_v
end

function boundary_triangulate(node_data, space_partition, boundary_symbol)
    boundary_node_id = node_data.boundary_dictionary[boundary_symbol]
    BT, N_nodes = BoundaryTriangulationBuild(node_data, boundary_node_id)

    # coeff search neighbours, > 1
    λ = 1.8f0

    # working variables
    node_ij    = zeros(Int32, 3)
    N_ij       = zeros(Int  , 2)
    ortho_v    = zeros(Float32, 3)
    temp_Δx    = zeros(Float32, 3)
    SP_temp_ij = [ SpacePartition_tData() for ij = 1:2 ]
    SP_temp_ij[1].ni_direction[1] = SP_temp_ij[2].ni_direction[1] = 1 # non sarebbe necessario

    # temp vectors for orientation
    v_orient = [ zeros(Float32,3) for vertex=1:3 ]
    v_orient_temp = deepcopy(v_orient)
    ix_vertices_orient = zeros(Int32, 3)

    # Initialization, first triangle
    #   first node
    first_boundary_node = findfirst(node_data.boundary_node_id .== boundary_node_id)
    node1 = node_data.boundary2global_ix[first_boundary_node]

    #   second node = nearest neighbor
    r = λ * node_data.spacing[node1]
    k_spacing_at_node = 1f0
    SP_temp_ij[1].coords_node .= node_data.xyz[node1,:]
    N = NNS!(node_data.xyz, r, k_spacing_at_node, space_partition, SP_temp_ij[1])
    node2 = node1
    min_distance = 1f10
    for i = 1:N
        node = SP_temp_ij[1].list_neighbors[i]
        if node ≠ node1
            if node_data.is_boundary[node]
                boundary_node = node_data.global2boundary_ix[node]
                if node_data.boundary_node_id[boundary_node] == boundary_node_id
                    distance_node = SP_temp_ij[1].list_distances[i]
                    if distance_node < min_distance
                        min_distance = distance_node
                        node2 = node
                    end
                end
            end
        end
    end

    # third node = nearest to 1 and 2
    node_ij[1] = node1
    node_ij[2] = node2
    discard_dot_condition = true
    node_in = node1
    length_ortho_v = norm3(ortho_v)
    node3 = next_node(node_ij, node_in, node_data, space_partition, boundary_node_id, BT, λ, SP_temp_ij, N_ij, ortho_v, length_ortho_v, discard_dot_condition)

    # orientazione primo triangolo
    ix_vertices_orient[1] = node1
    ix_vertices_orient[2] = node2
    ix_vertices_orient[3] = node3
    for vertex = 1 : 3
        node_ = ix_vertices_orient[vertex]
        for dim = 1 : 3
            v_orient[vertex][dim] = node_data.xyz[node_,dim]
        end
    end
    cross_triangle!(v_orient_temp, v_orient)
    boundary_node_1 = node_data.global2boundary_ix[node1]
    for dim = 1 : 3
        temp_Δx[dim] = node_data.boundary_normals[boundary_node_1,dim]
    end
    if dot3(v_orient_temp[1], temp_Δx) < 0
        temp_node = node1
        node1 = node2
        node2 = temp_node
    end

    # first triangle
    BT.E[1:3,1:3] .= [node1 node2 node3;
                      node2 node3 node1;
                      node3 node1 node2]
    BT.I[:,node1] = [1 3]
    BT.I[:,node2] = [1 2]
    BT.I[:,node3] = [2 3]
    BT.E[4,1:3] .= 1
    BT.ix_E[2] = 3

    # triangulation
    N_triangles = 2*N_nodes # rough estimate, poi eventualmente raddoppiare
    ix_tri = 1
    Tri = zeros(Int32, 3, N_triangles)
    Tri[:,1] = [node1, node2, node3]

    discard_dot_condition = false
    doubling_BT = 0
    while BT.ix_E[2] ≥ BT.ix_E[1] && doubling_BT ≤ 2
        edge = BT.ix_E[1]
        if BT.E[4,edge] > 0 # active
            node_i  = BT.E[1,edge]
            node_j  = BT.E[2,edge]
            node_in = BT.E[3,edge]

            length_ortho_v = ortho_vector!(ortho_v, node_i, node_j, node_in, node_data, temp_Δx)
            node_ij[1] = node_i
            node_ij[2] = node_j
            new_node = next_node(node_ij, node_in, node_data, space_partition, boundary_node_id, BT, λ, SP_temp_ij, N_ij, ortho_v, length_ortho_v, discard_dot_condition)
            if new_node > 0
                required_size = BT.ix_E[2] + 2
                if required_size > size(BT.E, 2)
                    BT = double_space_E_BoundaryTriangulationBuild(BT)
                    doubling_BT += 1
                end
                edge_i = edge_between_nodes(BT, node_i, new_node, edge)
                edge_j = edge_between_nodes(BT, node_j, new_node, edge)
                exist_edge_i = edge_i > 0
                exist_edge_j = edge_j > 0
                add_tri = 1
                if exist_edge_i || exist_edge_j # at least one edge exists
                    if exist_edge_i && exist_edge_j # both exist => fill the triangular hole
                        BT.E[4,edge] = BT.E[4,edge_i] = BT.E[4,edge_j] = 0 # three edges inactive
                        for e = 1:2
                            BT.I[e,node_i] = BT.I[e,node_j] = BT.I[e,new_node] = -1 # three nodes are inside
                        end
                    else # only one of the two edges already exists
                        node_A        = exist_edge_i ? node_j : node_i # nodo opposto all'existing edge
                        node_B        = exist_edge_i ? node_i : node_j # nodo adiacente all'existing edge
                        existing_edge = exist_edge_i ? edge_i : edge_j
                        BT.E[4,existing_edge] = 0 # inactive
                        new_edge = insert_edge_at_existing_node!(BT, edge, node_A, new_node, node_B)
                        substitute_edge!(BT, new_node, existing_edge, new_edge)
                        BT.I[1,node_B] = BT.I[2,node_B] = -1 # node_B is inside
                    end
                else # Both edge_i, edge_j non existing
                    if BT.I[1,new_node] == 0 # new_node is not on the front nor inside
                        BT.I[1,new_node] = insert_edge_at_existing_node!(BT, edge, node_i, new_node, node_j)
                        BT.I[2,new_node] = insert_edge_at_existing_node!(BT, edge, node_j, new_node, node_i)
                    else
                        # rivedere questo caso non posponendo senza violare il vincolo che ogni nodo sul fronte è connesso a 2 soli edge

                        # RIVEDERE!!!!!!!!!!!!!!!!!!!!!!!!

                        # edge vicini a new_node (e1,e2)
                        e1 = BT.I[1,new_node]
                        e2 = BT.I[2,new_node]
                        # nodi vicini a new_node (nn1,nn2)
                        nn1 = BT.E[1,e1] ; if nn1==new_node ; nn1 = BT.E[2,e1] ; end
                        nn2 = BT.E[1,e2] ; if nn2==new_node ; nn2 = BT.E[2,e2] ; end

                        k_ = 1
                        node_ij[3] = node_in # void initializ
                        postpone = true
                        nn_two_tri = nn1 # void initializ
                        e_two_tri  = e1  # void initializ
                        while (k_ <= 2) && postpone # check se next_node partendo dai nuovi 2 ipotetici edge (i->new_node e j->new_node) è un nodo vicino di new_node
                            node_ij[1] = k_==1 ? node_i : node_j
                            node_ij[2] = new_node
                            node_ij[3] = k_==1 ? node_j : node_i # node_in, opposto a i,j
                            length_ortho_v_ = ortho_vector!(ortho_v, node_ij[1], node_ij[2], node_ij[3], node_data, temp_Δx)
                            new_node_ = next_node(node_ij, node_ij[3], node_data, space_partition, boundary_node_id, BT, λ, SP_temp_ij, N_ij, ortho_v, length_ortho_v_, discard_dot_condition)
                            if new_node_==nn1
                                postpone = false
                                nn_two_tri = nn1
                                e_two_tri  = e1
                            end
                            if new_node_==nn2
                                postpone = false
                                nn_two_tri = nn2
                                e_two_tri  = e2
                            end
                            k_ += 1
                        end
                        if !postpone # debug: se trovato un fronte che si autointerseca, arresto qua
                            doubling_BT = 10 # per concludere qua
                            postpone = true
                            println("i=$(node_i)")
                            println("j=$(node_j)")
                            println("nn=$(new_node)")
                            println("nn1=$(nn1)")
                            println("nn2=$(nn2)")
                            println("ij1=$(node_ij[1])")
                            println("ij2=$(node_ij[2])")
                            println("nn2t=$(nn_two_tri)")
                        end

                        if postpone # new_node already on the front but 2 triangles cannot be added => postpone
                            add_tri = 0
                            new_edge = insert_edge!(BT, edge, node_i, node_j, node_in)
                            substitute_edge!(BT, node_i, edge, new_edge)
                            substitute_edge!(BT, node_j, edge, new_edge)
                        else # add 2 triangles
                            add_tri = 2

                            # opposite to (new_node_ coincident to new_node neighbour)
                            new_edge_ = insert_edge_at_existing_node!(BT, edge, node_ij[3], new_node, node_ij[1])
                            substitute_edge!(BT, new_node, e_two_tri, new_edge_)
                            # new_node_ coincident to new_node neighbour
                            new_edge_ = insert_edge_at_existing_node!(BT, edge, node_ij[1], nn_two_tri, new_node)
                            substitute_edge!(BT, nn_two_tri, e_two_tri, new_edge_)
                            BT.E[4,e_two_tri] = 0
                            node_ij[3] = nn_two_tri
                        end
                    end
                end

                # RIVEDERE!!!!!!!!!!!
                for ix_add_tri = 1 : add_tri
                    ix_tri += 1
                    if ix_tri > size(Tri, 2)
                        Tri = [Tri Tri]
                    end

                    ix_vertices_orient[1] = ix_add_tri==1 ? node_i : node_ij[1]
                    ix_vertices_orient[2] = ix_add_tri==1 ? node_j : node_ij[2]
                    ix_vertices_orient[3] = ix_add_tri==1 ? new_node : node_ij[3]

                    # Orientation
                    for vertex = 1 : 3
                        node_ = ix_vertices_orient[vertex]
                        for dim = 1 : 3
                            v_orient[vertex][dim] = node_data.xyz[node_,dim]
                        end
                    end
                    cross_triangle!(v_orient_temp, v_orient)
                    boundary_node_ = node_data.global2boundary_ix[node_i]
                    for dim = 1 : 3
                        temp_Δx[dim] = node_data.boundary_normals[boundary_node_,dim]
                    end
                    normal_dot = dot3(v_orient_temp[1], temp_Δx)
                    if normal_dot < 0
                        ix_vertices_orient[1] = node_j
                        ix_vertices_orient[2] = node_i
                    end
                    for vertex = 1 : 3
                        Tri[vertex,ix_tri] = ix_vertices_orient[vertex]
                    end
                end
            end
        end
        BT.ix_E[1] += 1
    end
    Tri = Tri[:,1:ix_tri]
    return Tri
end
