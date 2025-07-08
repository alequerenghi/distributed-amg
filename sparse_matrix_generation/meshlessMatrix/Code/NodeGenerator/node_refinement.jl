struct RefinementParameters
          n_iterations::Int64
           n_neighbors::Float32
            multiplier::Float32
    denominator_factor::Float32
      projection_layer::Float32
end

function repel_radial_force(d::Float32, refinement_parameters::RefinementParameters)::Float32
    @fastmath d = d*d + refinement_parameters.denominator_factor
    return @fastmath ( 1.0f0 / (d*d) )
end

function node_refinement!(node_coords, geometry_parameters, spacing_parameters, refinement_parameters)
    @printf("Refinement: ")
    N_nodes = size(node_coords, 1)

    volume = 0.5

    Nx = trunc(Int32, cbrt(N_nodes/volume))
    space_partition = SpacePartition(Nx, Nx, Nx, N_nodes, periodic=geometry_parameters.periodic)
    space_inversion!(space_partition, node_coords)
    space_partition_node_reordering!(space_partition, node_coords)

    χ = 0.553 * cbrt( refinement_parameters.n_neighbors )
                #threshold_last_projections = refinement_parameters.projection_layer / 2f0 # 0.05
    N_gradient_iterations_last_projections = 5    # 5

    is_boundary      = BitVector(undef, N_nodes)
    node_spacing     =   zeros(Float32, N_nodes)
    boundary_node_id = zeros(Int8   , N_nodes)
    boundary_normals = zeros(Float32, N_nodes, 3)

    @fastmath @inbounds for node = 1 : N_nodes
        distance_gyroid = getDistance(node_coords[node,1], node_coords[node,2], node_coords[node,3], geometry_parameters)
        node_spacing[node] = spacing_function(node_coords[node,1], node_coords[node,2], node_coords[node,3], spacing_parameters, geometry_parameters, distance_gyroid)
    end

    N_threads    = nthreads()
    n_iterations = refinement_parameters.n_iterations
    for refinement_iteration = 1 : n_iterations
        is_last_refinement_iteration = refinement_iteration == n_iterations
        @threads for proc = 1 : N_threads

            # Private variables
            repel_force = Vector{Float32}(undef, 3)
            SP_temp     = SpacePartition_tData()

            chunk_ix1, chunk_ix2 = vector_chunk_ix(N_nodes, N_threads, proc)
            @fastmath @inbounds for node = chunk_ix1 : chunk_ix2
                spacing_at_node = node_spacing[node]

                if !is_last_refinement_iteration
                    repel_force .= 0
                    for dim = 1 : 3
                        SP_temp.coords_node[dim] = node_coords[node,dim] # occhio, è fatto qua e non in NNS!
                    end
                    r_hypersphere   = Float32( χ * spacing_at_node )
                    N_neighbors_eff = NNS!(node_coords, r_hypersphere, space_partition, SP_temp)

                    min_dist = 1f6
                    for ix_neighbor_node = 1 : N_neighbors_eff
                        neighbor_node = SP_temp.list_neighbors[ix_neighbor_node]
                        if neighbor_node ≠ node
                            dist_neighbor_node = SP_temp.list_distances[ix_neighbor_node]
                            neighbor_node_spacing = node_spacing[neighbor_node]
                            force = repel_radial_force( dist_neighbor_node / neighbor_node_spacing, refinement_parameters) / dist_neighbor_node
                            if dist_neighbor_node > 1f-6
                                if dist_neighbor_node < min_dist
                                    min_dist = dist_neighbor_node
                                end
                                for dim = 1 : 3
                                    repel_force[dim] += force * SP_temp.list_Δx[ix_neighbor_node,dim]
                                end
                            end
                        end
                    end

                    λ = refinement_parameters.multiplier * min_dist
                    for dim = 1 : 3
                        node_coords[node,dim] -= λ * repel_force[dim]
                    end
                end # end if !is_last_refinement_iteration

                # groovy surfaces, ID = 1
                distanceValue = getDistance(node_coords[node,1], node_coords[node,2], node_coords[node,3], geometry_parameters)
                thickness    = refinement_parameters.projection_layer * spacing_at_node
                #thickness = is_last_refinement_iteration ? refinement_parameters.projection_layer * spacing_at_node : 0f0
                groovy_surface_projection_condition = distanceValue < thickness
                projected = false
                if groovy_surface_projection_condition # | is_boundary[node]
                    projected = true
                    N_gradient_iterations = is_last_refinement_iteration ? N_gradient_iterations_last_projections : 1
                    for gradient_iteration = 1 : N_gradient_iterations
                        node_coords[node,1],
                        node_coords[node,2],
                        node_coords[node,3] = getCoordinatesAfterGradientStep(node_coords[node,1],
                                                                              node_coords[node,2],
                                                                              node_coords[node,3], geometry_parameters)
                    end
                    if is_last_refinement_iteration
                        distanceValue, normalX, normalY, normalZ = getLevelSetValues(node_coords[node,1], node_coords[node,2], node_coords[node,3], geometry_parameters)
                        TPMSboundaryId = 1
                        set_boundary_normals_and_id!(boundary_node_id, boundary_normals, node, is_last_refinement_iteration, TPMSboundaryId,
                                                    nx = normalX,
                                                    ny = normalY,
                                                    nz = normalZ)
                    end
                end

                # periodicità lungo x, y, z
                for dim = 1 : 3
                    if node_coords[node,dim] < 0.0
                        if space_partition.periodic[dim]
                            node_coords[node,dim] += 1.0
                        else
                            node_coords[node,dim] = 0.0
                        end
                    end
                    if node_coords[node,dim] > 1.0
                        if space_partition.periodic[dim]
                            node_coords[node,dim] -= 1.0
                        else
                            node_coords[node,dim] = 1.0
                        end
                    end
                end

                # sezione ingresso
                halfWidthInletSection = 0.41f0 * spacing_at_node
                x0 =     halfWidthInletSection
                x1 = 1 - halfWidthInletSection
                if ( node_coords[node,1] < x0 ) || ( node_coords[node,1] > x1 )
                    node_coords[node,1] = 0
                end

                is_boundary[node] = projected
                node_spacing[node] = spacing_function(node_coords[node,1], node_coords[node,2], node_coords[node,3], spacing_parameters, geometry_parameters, distanceValue)
            end
        end
        # Spacing & space_inversion
        space_inversion!(space_partition, node_coords)
        progress_bar(refinement_iteration, n_iterations)
    end
    @printf("> done\n")
    boundary_node_id    = boundary_node_id[is_boundary]
    boundary_normals    = boundary_normals[is_boundary,:]
    boundary_dictionary = Dict(:TPMS => 1)

    node_data = NodeData(node_coords, node_spacing, is_boundary, boundary_node_id, boundary_dictionary, boundary_normals)

    return node_data, space_partition
end
