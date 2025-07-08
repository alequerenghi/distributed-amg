function L_solve_LDL_bulk!(LDL, b, p)
    @fastmath @inbounds begin
    for i = 1 : p
        s1 = 0.0
        for k = 1 : i-1
            v   = LDL[k,i]
            s1 += v * b[k,1]
        end
        b[i,1] -= s1
    end
    end
    return nothing
end

# RHS è matrice (p x number_of_RHS)
function U_solve_LDL_bulk!(LDL, b, p)
    @fastmath @inbounds begin
    for i = p : -1 : 1
        s1 = 0.0
        for k = i+1 : p
            v   = LDL[k,i]
            s1 += v * b[k,1]
        end
        ii = LDL[i,i]
        b[i,1] = ( b[i,1] - s1 ) / ii
    end
    end
    return nothing
end

function ∂RBF_in_RHS_bulk!(RBF_FD_temp::RBF_FD_tData, ε, n)
    RHS = RBF_FD_temp.RHS
    ε²  = ε * ε
    for i = 1 : n
        r² = squared_distance_nodes(RBF_FD_temp.list_Δx, i)
        ϕ  = RBF(ε², r²)

        dot_product_i = 0.0
        if RBF_FD_temp.is_Neumann[i]
            for dim = 1:3
                dot_product_i += -RBF_FD_temp.list_Δx[i,dim] * RBF_FD_temp.list_normals[i,dim]
            end
        end
        if RBF_FD_temp.is_Neumann[i]
            RHS[i,1] = -ε/ϕ * dot_product_i
        else
            RHS[i,1] = ϕ
        end
    end
    return nothing
end

function ∂poly_in_RHS_bulk!(RBF_FD_temp::RBF_FD_tData, RBF_parameters::RBF_FD_parameters, ε, n)
    if RBF_parameters.m_poly_terms > 0
        RBF_FD_temp.RHS[1 + n,1] = 1
    end
    return nothing
end

function RBF_FD_stencil_bulk!(spacing_at_center, RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData,
                         sp::SpacePartition, RBF_FD_temp::RBF_FD_tData, SP_temp::SpacePartition_tData, compute_RBF_FD)

    xyz = node_data.xyz
    n   = RBF_parameters.n_local_nodes
    χ   = 1.1 * 0.553 * cbrt( n ) # ∛( 3/4π√2 ), fattore 1.1 per trovarne subito un pò più di quelli voluti
    r_hypersphere = Float32( χ*spacing_at_center )
    
    n_found = 0
    while n_found < n
        n_found, boundaryNodes = NNS_ordered!(node_data, r_hypersphere, sp, SP_temp)
        if n_found == 0
            r_hypersphere *= 2
        else
            r_hypersphere *= Float32( 1.1 * cbrt( n / n_found ) ) # 1.1 per trovarne di più di quelli voluti
        end
    end
    n_stencil = n
    fill_is_Neumann!(RBF_FD_temp, node_data, boundary_data, SP_temp, n)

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
            if RBF_FD_temp.is_Neumann[i]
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
        end
        ε = Float64(RBF_parameters.ε_adimensional / spacing_at_center)

        M  = RBF_FD_temp.M
        M .= 0
        RBF_in_M!( RBF_FD_temp,                 ε, n_stencil)
        poly_in_M!(RBF_FD_temp, RBF_parameters, ε, n_stencil)

        RHS  = RBF_FD_temp.RHS
        RHS .= 0
        ∂RBF_in_RHS_bulk!( RBF_FD_temp,                 ε, n_stencil)
        ∂poly_in_RHS_bulk!(RBF_FD_temp, RBF_parameters, ε, n_stencil)

        fact_M = RBF_FD_temp.fact_M
        size_matrix = n_stencil + RBF_parameters.m_poly_terms

        LDL_factorization!(fact_M,   M, size_matrix)
        L_solve_LDL_bulk!(fact_M, RHS, size_matrix)
        U_solve_LDL_bulk!(fact_M, RHS, size_matrix)

        RHS_temp  = RBF_FD_temp.RHS_temp
        RHS_temp .= RHS

        # riscalaggio per ε nodi Neumann
        for i = 1 : n_stencil
            if RBF_FD_temp.is_Neumann[i]
                RHS_temp[i,1] /= ε
            end
        end

    end
    return n_stencil
end

function RBF_FD_bulk(RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition,
                     c::CartesianPlaneYZ)
    N_threads = nthreads()
    N_unknowns = node_data.N_internal_nodes
    N_knowns   = node_data.N_boundary_nodes

    inside = (c.distance .≥ 0)[:]
    RBF_FD_centers   = Int32.( findall(inside) )
    N_RBF_FD_centers = length(RBF_FD_centers)

    N_columns    = [ N_unknowns ; N_knowns ]
    CSC_pointers = [ zeros(Int32, N_threads, N_columns[i]) for i ∈ eachindex(N_columns) ]
    sparse_data  = Vector{SparseMatrixCSC_data}(undef, length(N_columns))

    number_of_∂ = 1
    ∂Operators  = Vector{∂Operator}(undef, number_of_∂)
    for RBF_FD_phase = 1 : 2 # conteggio vicini e allocazione memoria esatta : calcolo RBF-FD e scrittura
        compute_RBF_FD = RBF_FD_phase==2
        @threads for thread_id = 1 : N_threads
            SP_temp     = SpacePartition_tData()
            RBF_FD_temp = RBF_FD_tData(RBF_parameters)
            chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
            for RBF_FD_node = chunk_ix_1 : chunk_ix_2
                linearIndex = RBF_FD_centers[RBF_FD_node]
                for dim = 1 : 3
                    SP_temp.coords_node[dim] = getCoordinate(c, linearIndex, dim)
                end
                s_at_node = c.spacing[linearIndex]
                n_nodes_stencil_computed = RBF_FD_stencil_bulk!(s_at_node, RBF_parameters, node_data, boundary_data,
                                                                sp, RBF_FD_temp, SP_temp, compute_RBF_FD)

                for k = 1 : n_nodes_stencil_computed
                    neighbor_node = SP_temp.list_neighbors[k]
                    if node_data.is_boundary[neighbor_node]
                        j_neighbor_node = node_data.global2boundary_ix[neighbor_node]
                        neighbor_type = 2
                    else
                        j_neighbor_node = node_data.global2internal_ix[neighbor_node]
                        neighbor_type = 1
                    end
                    if RBF_FD_phase == 1
                        CSC_pointers[neighbor_type][thread_id, j_neighbor_node] += 1
                    else
                        ptr_val = CSC_pointers[neighbor_type][thread_id, j_neighbor_node]
                        sparse_data[neighbor_type].rowval[ptr_val] = RBF_FD_node
                        i∂ = 1
                        sparse_data[neighbor_type].nzval[i∂][ptr_val] = RBF_FD_temp.RHS_temp[k,i∂]
                        CSC_pointers[neighbor_type][thread_id, j_neighbor_node] += 1
                    end
                end
            end
        end
        if RBF_FD_phase == 1
            for ix_uk = 1 : 2 # unknown : known
                number_of_coefficients     = sum(CSC_pointers[ix_uk])
                sparse_data[ix_uk]         = SparseMatrixCSC_data(N_RBF_FD_centers, N_columns[ix_uk], number_of_∂, number_of_coefficients)
                sparse_data[ix_uk].colptr .= colptr_from_CSC_pointers(CSC_pointers[ix_uk])
                cumsum_pointers!(CSC_pointers[ix_uk])
            end
        else
            i∂ = 1
            ∂Operators[i∂] = ∂Operator(sparse_from_CSC_data(sparse_data[1], i∂),
                                       sparse_from_CSC_data(sparse_data[2], i∂))
        end
    end
    return ∂Operators[1], RBF_FD_centers
end

function setFieldFromVector!(c::CartesianPlaneYZ, f::AbstractVector, linearIndexes)
    for ix = eachindex(f)
        linearIndex = linearIndexes[ix]
        c.field[linearIndex] = f[ix]
    end
    return nothing
end