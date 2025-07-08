function ∂²RBF(RBF_FD_temp::RBF_FD_tData, neighbor_node, ε, ϕ)
    dot_product = 0.0
    for dim = 1:3
        # dot_product = (x₁-x₂)⋅ n where x₁ = x_center_stencil, x₂ = x_neighbor, n = normal at center
        # remember list_Δx = x_neighbor - x_center_stencil => the minus sign, but here it does not change anything
        dot_product += -RBF_FD_temp.list_Δx[neighbor_node,dim] * RBF_FD_temp.list_normals[1,dim]
    end
    return ( 1 - (dot_product*ε/ϕ)^2 ) * ε^2 / ϕ
end

function ∂RBF_in_RHS_boundaryLapl!(RBF_FD_temp::RBF_FD_tData, ε, n)
    RHS = RBF_FD_temp.RHS
    ε²  = ε * ε
    for i = 1 : n
        r² = squared_distance_nodes(RBF_FD_temp.list_Δx, i)
        ϕ  = RBF(ε², r²)
        for ix_RHS = 1 : 3
            RHS[i,ix_RHS] = ∂RBF(RBF_FD_temp, i, ε, ϕ, ix_RHS)
        end
        ix_RHS = 4 # ∇²
        RHS[i,ix_RHS] = ∇²RBF(ε, ϕ) - ∂²RBF(RBF_FD_temp, i, ε, ϕ)
    end
    return nothing
end

function RBF_FD_stencil_boundaryLapl!(spacing_at_center,
                         RBF_parameters::RBF_FD_parameters, node_data::NodeData,
                         sp::SpacePartition,
                         RBF_FD_temp::RBF_FD_tData, SP_temp::SpacePartition_tData, compute_RBF_FD)

    xyz = node_data.xyz
    n   = RBF_parameters.n_local_nodes
    χ   = 1.1 * 0.553 * cbrt( n ) # ∛( 3/4π√2 ), fattore 1.1 per trovarne subito un pò più di quelli voluti
    r_hypersphere = Float32( χ*spacing_at_center )

    n_found = 0
    while n_found < n
        n_found = NNS_ordered_boundaryLapl!(node_data, r_hypersphere, sp, SP_temp)
        if n_found == 0
            r_hypersphere *= 2
        else
            r_hypersphere *= Float32( 1.1 * sqrt( n / n_found ) ) # 1.1 per trovarne di più di quelli voluti
        end
    end
    n_stencil = n
    RBF_FD_temp.is_Neumann .= false

    if compute_RBF_FD
        Δx  = RBF_FD_temp.Δx
        for i = 1 : n_stencil
            neighbor_node = SP_temp.list_neighbors[i]
            for dim = 1 : 3
                Δx[dim] = Float64( xyz[neighbor_node,dim] ) - Float64( SP_temp.coords_node[dim] )
                if sp.periodic[dim]
                    if Δx[dim] > 0.75
                        Δx[dim] -= 1
                    elseif Δx[dim] < -0.75
                        Δx[dim] += 1
                    end
                end
                RBF_FD_temp.list_Δx[i,dim] = Δx[dim]
            end
            boundary_neighbor_node = node_data.global2boundary_ix[neighbor_node]
            norm_Δx = 0.0
            for dim = 1 : 3
                Δx[dim] = Float64( node_data.boundary_normals[boundary_neighbor_node,dim] )
                norm_Δx += Δx[dim]^2
            end
            Δx ./= sqrt(norm_Δx)
            for dim = 1 : 3
                RBF_FD_temp.list_normals[i,dim] = Δx[dim]
            end
        end
        ε = Float64(RBF_parameters.ε_adimensional / spacing_at_center)

        M  = RBF_FD_temp.M
        M .= 0
        RBF_in_M!( RBF_FD_temp, ε, n_stencil)

        #poly_in_M!(RBF_FD_temp, RBF_parameters, ε, n_stencil)
        ixRow = n_stencil + 1
        for ixPoly = 1 : n_stencil
            M[ixRow, ixPoly] = M[ixPoly, ixRow] = 1 # poly = const
        end

        RHS  = RBF_FD_temp.RHS
        RHS .= 0
        ∂RBF_in_RHS_boundaryLapl!(RBF_FD_temp, ε, n_stencil)

        fact_M = RBF_FD_temp.fact_M
        size_matrix = n_stencil + 1 # + RBF_parameters.m_poly_terms

        LDL_factorization!(fact_M,   M, size_matrix)
        solve_LDL!(        fact_M, RHS, size_matrix)

        RHS_temp  = RBF_FD_temp.RHS_temp
        RHS_temp .= RHS

    end
    return n_stencil
end

function RBF_FD_boundaryLapl(RBF_parameters::RBF_FD_parameters, node_data::NodeData, sp::SpacePartition)
    @printf("RBF-FD stencils... ")
    N_threads = nthreads()
    
    i_to_select      = node_data.is_boundary
    RBF_FD_centers   = Int32.( findall(i_to_select) ) # indici globali dei nodi dove fare RBF-FD
    N_RBF_FD_centers = sum(i_to_select)

    N_columns    = N_RBF_FD_centers
    CSC_pointers = zeros(Int32, N_threads, N_columns)
    sparse_data  = SparseMatrixCSC_data(1, 1, 1, 1)

    number_of_∂ = 4
    ∂Operators  = Vector{SparseMatrixCSC{Float64, Int32}}(undef, number_of_∂)
    for RBF_FD_phase = 1 : 2 # conteggio vicini e allocazione memoria esatta : calcolo RBF-FD e scrittura
        compute_RBF_FD = RBF_FD_phase==2
        @threads for thread_id = 1 : N_threads
            SP_temp     = SpacePartition_tData()
            RBF_FD_temp = RBF_FD_tData(RBF_parameters)
            chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
            for RBF_FD_node = chunk_ix_1 : chunk_ix_2
                node = RBF_FD_centers[RBF_FD_node]
                for dim = 1 : 3
                    SP_temp.coords_node[dim]  = node_data.xyz[node,dim]
                end
                s_at_node = node_data.spacing[node]
                n_nodes_stencil_computed = RBF_FD_stencil_boundaryLapl!(s_at_node, RBF_parameters, node_data, sp, 
                                                                        RBF_FD_temp, SP_temp,
                                                                        compute_RBF_FD)
                # ora i coefficienti sono in RBF_FD_temp.RHS_temp
                for k = 1 : n_nodes_stencil_computed
                    neighbor_node = SP_temp.list_neighbors[k]
                    j_neighbor_node = node_data.global2boundary_ix[neighbor_node]
                    if RBF_FD_phase == 2
                        ptr_val = CSC_pointers[thread_id, j_neighbor_node]
                        sparse_data.rowval[ptr_val] = RBF_FD_node
                        for i∂ = 1 : number_of_∂
                            sparse_data.nzval[i∂][ptr_val] = RBF_FD_temp.RHS_temp[k,i∂]
                        end
                    end
                    CSC_pointers[thread_id, j_neighbor_node] += 1
                end
            end
        end
        if RBF_FD_phase == 1
            number_of_coefficients = sum(CSC_pointers)
            sparse_data         = SparseMatrixCSC_data(N_RBF_FD_centers, N_columns, number_of_∂, number_of_coefficients)
            sparse_data.colptr .= colptr_from_CSC_pointers(CSC_pointers)
            cumsum_pointers!(CSC_pointers)
        else
            for i∂ = 1 : number_of_∂
                ∂Operators[i∂] = sparse_from_CSC_data(sparse_data, i∂)
            end
        end
    end

    @printf("done\n")
    return ∂Operators[4]
end