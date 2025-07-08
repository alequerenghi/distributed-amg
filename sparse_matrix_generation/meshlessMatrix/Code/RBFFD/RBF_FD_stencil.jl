struct RBF_FD_tData
                M::Matrix{Float64}
           fact_M::Matrix{Float64}
              RHS::Matrix{Float64}
         RHS_temp::Matrix{Float64}
               Δx::Vector{Float64}
          list_Δx::Matrix{Float64}
     list_normals::Matrix{Float64}
       is_Neumann::BitVector
                e::Exponents
    function RBF_FD_tData(RBF_parameters::RBF_FD_parameters)
        n = RBF_parameters.n_local_nodes
        m = RBF_parameters.m_poly_terms
        dim_M         = n+m
        M             = zeros(dim_M, dim_M)
        fact_M        = zeros(dim_M, dim_M)
        RHS           = zeros(dim_M, 5)
        RHS_temp      = zeros(dim_M, 5)
        Δx            = zeros(3)
        list_Δx       = zeros(n, 3)
        list_normals  = zeros(n, 3)
        is_Neumann    = BitVector(undef, n)
        e             = zeros(Int, 3)
        new(M, fact_M,
            RHS, RHS_temp,
            Δx, list_Δx, list_normals, is_Neumann, e)
    end
end

function RBF(ε², r²)
    return sqrt( 1 + ε² * r² )
end

function squared_distance_nodes(x, i)
    r² = 0.0
    for dim = 1 : 3
        r² += x[i,dim]^2
    end
    return r²
end

function squared_distance_nodes(x, i, j)
    r² = 0.0
    for dim = 1 : 3
        r² += ( x[j,dim] - x[i,dim] )^2
    end
    return r²
end

function RBF_in_M!(RBF_FD_temp, ε, n)
    M  = RBF_FD_temp.M
    ε² = ε^2
    for j = 1:n
        Neumann_j = RBF_FD_temp.is_Neumann[j]
        for i = 1:j # sopradiagonale, diagonale compresa
            Neumann_i = RBF_FD_temp.is_Neumann[i]
            r² = squared_distance_nodes(RBF_FD_temp.list_Δx, i, j)
            ϕ  = RBF(ε², r²)
            if !Neumann_i && !Neumann_j
                M[i,j] = M[j,i] = ϕ
            else # sottocasi
                if Neumann_i && Neumann_j # intersezione righe e colonne Neumann
                    dot_product_i = 0.0
                    dot_product_j = 0.0
                    dot_product_n = 0.0
                    for dim = 1:3
                        Δx = RBF_FD_temp.list_Δx[i,dim] - RBF_FD_temp.list_Δx[j,dim]
                        dot_product_i += Δx*RBF_FD_temp.list_normals[i,dim]
                        dot_product_j += Δx*RBF_FD_temp.list_normals[j,dim]
                        dot_product_n += RBF_FD_temp.list_normals[i,dim] * RBF_FD_temp.list_normals[j,dim]
                    end
                    M[i,j] = M[j,i] = (ε²/ϕ^3)*dot_product_i*dot_product_j - (1/ϕ)*dot_product_n
                else # solo una riga o una colonna Neumann
                    dot_direction = 0.0
                    normal_index = Neumann_j ? j : i
                    for dim = 1 : 3
                        # Δx = x_evaluation(i) - x_neighbor(j)
                        Δx = RBF_FD_temp.list_Δx[i,dim] - RBF_FD_temp.list_Δx[j,dim]
                        dot_direction += Δx * RBF_FD_temp.list_normals[normal_index,dim]
                    end
                    if Neumann_j
                        # because I need ∂₂\∂n, i.e., with respect to x_neighbor(j) coordinates, which has negative sign in Δx
                        dot_direction *= -1
                    end
                    M[i,j] = M[j,i] = (ε/ϕ)*dot_direction
                end
            end
        end
    end
    return nothing
end

function poly_3D(Δx, e::Exponents)
    poly = 1.0
    for dim = 1 : 3
        if e[dim] > 0 ; poly *= Δx[dim] ^ e[dim] ; end
        if e[dim] < 0 ; poly *= 0.0              ; end
    end
    return poly
end

function ∂poly_3D(Δx, e::Exponents, dim_∂, e_temp::Exponents)
    factor  = e[dim_∂]
    e_temp .= e
    e_temp[dim_∂] -= 1
    return factor * poly_3D(Δx, e_temp)
end

function poly_in_M!(RBF_FD_temp::RBF_FD_tData, RBF_parameters::RBF_FD_parameters, ε, n)
    M            = RBF_FD_temp.M
    poly_base    = RBF_parameters.poly_base
    m_poly_terms = RBF_parameters.m_poly_terms

    Δx = RBF_FD_temp.Δx
    shift_RBF_indices = n
    for i = 1 : n
        for dim = 1 : 3
            Δx[dim] = ε * RBF_FD_temp.list_Δx[i,dim]
        end
        for poly_term = 1 : m_poly_terms
            j = poly_term + shift_RBF_indices
            if RBF_FD_temp.is_Neumann[i]
                dot_direction = 0.0
                for dim = 1 : 3
                    dot_direction += ∂poly_3D(Δx, poly_base[poly_term], dim, RBF_FD_temp.e) * RBF_FD_temp.list_normals[i,dim]
                end
                M[i,j] = dot_direction # parte d/dn divisa per ε
            else
                M[i,j] = poly_3D(Δx, poly_base[poly_term])
            end
            M[j,i] = M[i,j]
        end
    end
    return nothing
end

# ∂ϕ\∂ξ_dim
function ∂RBF(RBF_FD_temp::RBF_FD_tData, neighbor_node, ε, ϕ, dim)
    # Here I need ∂RBF\∂x_center
    # but list_Δx = x_neighbor_node - x_center_stencil => the minus sign
    Δx = -RBF_FD_temp.list_Δx[neighbor_node,dim]
    return Δx * ε^2 / ϕ
end

# ∂²ϕ\∂ξ_dim²
# function ∂²RBF(RBF_FD_temp::RBF_FD_tData, neighbor_node, ε, ϕ, dim)
#     # The minus sign because of the same as before, but here it does not change anything
#     Δx = -RBF_FD_temp.list_Δx[neighbor_node,dim]
#     return ( 1 - (Δx*ε/ϕ)^2 ) * ε^2 / ϕ
# end

# ∇²ϕ rispetto ξ_dims
function ∇²RBF(ε, ϕ)
    return ε^2 * ( 1/ϕ^3 + 2/ϕ )
end

function ∇⁴RBF(ε, ϕ)
    return -ε^4 * 15 / ϕ^7
end

function ∂RBF_in_RHS!(RBF_FD_temp::RBF_FD_tData, ε, n, switch_to_interp_in_∇²_at_this_node)
    RHS = RBF_FD_temp.RHS
    ε²  = ε * ε
    for i = 1 : n
        r² = squared_distance_nodes(RBF_FD_temp.list_Δx, i)
        ϕ  = RBF(ε², r²)

        dot_product_i = 0.0
        if RBF_FD_temp.is_Neumann[i]
            for dim = 1:3
                # dot_product_i = (x₁-x₂)⋅ n where x₁ = x_center_stencil, x₂ = x_neighbor, n = normal at neighbor i
                # remember list_Δx = x_neighbor - x_center_stencil => the minus sign
                dot_product_i += -RBF_FD_temp.list_Δx[i,dim] * RBF_FD_temp.list_normals[i,dim]
            end
        end

        for ix_RHS = 1 : 3 # ∇ => ∂(base)\∂ξ_dim, dim = ix_RHS, at stencil center
            if RBF_FD_temp.is_Neumann[i]
                # ∂( (1/ε)∂₂ϕ\∂n )\∂ξ_dim
                #               -
                RHS[i,ix_RHS] = (ε/ϕ)^3 * (-RBF_FD_temp.list_Δx[i,ix_RHS])*dot_product_i - ε/ϕ * RBF_FD_temp.list_normals[i,ix_RHS]
            else
                # ∂ϕ\∂ξ_dim
                RHS[i,ix_RHS] = ∂RBF(RBF_FD_temp, i, ε, ϕ, ix_RHS)
            end
        end

        ix_RHS = 4 # ∇² or interpolation
        if switch_to_interp_in_∇²_at_this_node
            # Interpolation = base at stencil center
            if RBF_FD_temp.is_Neumann[i]
                # (1/ε)∂₂ϕ\∂n
                RHS[i,ix_RHS] = -ε/ϕ * dot_product_i
            else
                # ϕ
                RHS[i,ix_RHS] = ϕ
            end
        else
            # ∇²
            if RBF_FD_temp.is_Neumann[i]
                RHS[i,ix_RHS] = (ε/ϕ)^3 * (2 + 3/ϕ^2) * dot_product_i
            else
                RHS[i,ix_RHS] = ∇²RBF(ε, ϕ)
            end
        end
        ix_RHS = 5 # ∇⁴ or interpolation
        if RBF_FD_temp.is_Neumann[i]
            RHS[i,ix_RHS] = -105 * dot_product_i * ε^5 / ϕ^9
        else
            RHS[i,ix_RHS] = ∇⁴RBF(ε, ϕ)
        end
    end
    return nothing
end

function ∂poly_in_RHS!(RBF_FD_temp::RBF_FD_tData, RBF_parameters::RBF_FD_parameters, ε, n, switch_to_interp_in_∇²_at_this_node)
    RHS          = RBF_FD_temp.RHS
    m_poly_terms = RBF_parameters.m_poly_terms
    shift_RBF_indices = n

    # first derivatives ∂
    for ix_RHS = 1 : 3
        for poly_term = 1 : m_poly_terms
            i = poly_term + shift_RBF_indices
            RHS[i,ix_RHS] = ε * RBF_parameters.∂_poly_base[ix_RHS][poly_term]
        end
    end

    # ∇², second derivatives ∂
    ix_RHS = 4
    if switch_to_interp_in_∇²_at_this_node
        if m_poly_terms > 0
            i = 1 + shift_RBF_indices
            RHS[i,ix_RHS] = 1
            # gli altri termini sono già tutti 0 prchè RHS è azzerato ogni volta
        end
    else
        for poly_term = 1 : m_poly_terms
            i = poly_term + shift_RBF_indices
            coefficient    = RBF_parameters.∂_poly_base[4][poly_term]
            coefficient_∇⁴ = RBF_parameters.∂_poly_base[5][poly_term]
            RHS[i,4] += ε^2 * coefficient # occhio al += (sommo due operatori)
            RHS[i,5] += ε^4 * coefficient_∇⁴ # occhio al += (sommo due operatori)
        end
    end
    return nothing
end

function fill_is_Neumann!(RBF_FD_temp::RBF_FD_tData, node_data::NodeData, boundary_data::BoundaryData, SP_temp::SpacePartition_tData, n)
    for i = 1 : n
        neighbor_node = SP_temp.list_neighbors[i]
        RBF_FD_temp.is_Neumann[i] = false
        if node_data.is_boundary[neighbor_node]
            boundary_neighbor_node = node_data.global2boundary_ix[neighbor_node]
            if boundary_data.β[boundary_neighbor_node] != 0.0
                RBF_FD_temp.is_Neumann[i] = true
            end
        end
    end
    return nothing
end

function find_nearest_node!(node_data::NodeData, sp::SpacePartition, SP_temp::SpacePartition_tData)
    r_hypersphere = 1f0 / sp.cell_subdivisions[4]
    n_found = 0
    while n_found == 0
        n_found, boundaryNodes = NNS_ordered!(node_data, r_hypersphere, sp, SP_temp)
        if n_found == 0
            r_hypersphere *= 2
        end
    end
    return SP_temp.list_neighbors[1]
end

function RBF_FD_stencil!(spacing_at_center, RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData,
                         sp::SpacePartition, RBF_FD_temp::RBF_FD_tData, SP_temp::SpacePartition_tData,
                         switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)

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
        ∂RBF_in_RHS!( RBF_FD_temp,                 ε, n_stencil, switch_to_interp_in_∇²_at_this_node)
        ∂poly_in_RHS!(RBF_FD_temp, RBF_parameters, ε, n_stencil, switch_to_interp_in_∇²_at_this_node)

        fact_M = RBF_FD_temp.fact_M
        size_matrix = n_stencil + RBF_parameters.m_poly_terms

        LDL_factorization!(fact_M,   M, size_matrix)
        solve_LDL!(        fact_M, RHS, size_matrix)

        RHS_temp  = RBF_FD_temp.RHS_temp
        RHS_temp .= RHS

        # riscalaggio per ε nodi Neumann
        for i = 1 : n_stencil
            if RBF_FD_temp.is_Neumann[i]
                for j_RHS = 1 : 5
                    RHS_temp[i,j_RHS] /= ε
                end
            end
        end

    end
    return n_stencil
end

function RBF_FD(RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition, query_locations_data...)

    N_threads     = nthreads() #da modificare
    interpolation = length(query_locations_data) > 0
    switch_to_interp_in_∇²_at_this_node = interpolation
    if length(query_locations_data) > 1 # oltre a location aggiungo un flag per avere ∇² in 4 posizione nel ∂Operator
        switch_to_interp_in_∇²_at_this_node = false
    end

    j_is_unknown = .!node_data.is_boundary
    N_unknowns   = sum(  j_is_unknown)
    N_knowns     = sum(.!j_is_unknown)
    if interpolation
        @printf("RBF-FD interpolation... ")
        query_locations    = query_locations_data[1]
        #spacing_parameters = query_locations_data[2]
        N_RBF_FD_centers   = size(query_locations, 1)
    else
        @printf("RBF-FD stencils... ")
        i_to_select      = .!node_data.is_boundary
        RBF_FD_centers   = Int32.( findall(i_to_select) ) # indici globali dei nodi dove fare RBF-FD
        N_RBF_FD_centers = sum(i_to_select)
    end

    N_columns    = [ N_unknowns ; N_knowns ]
    CSC_pointers = [ zeros(Int32, N_threads, N_columns[i]) for i ∈ eachindex(N_columns) ]
    sparse_data  = Vector{SparseMatrixCSC_data}(undef, length(N_columns))

    number_of_∂ = 5
    ∂Operators  = Vector{∂Operator}(undef, number_of_∂)

    for RBF_FD_phase = 1 : 2 # conteggio vicini e allocazione memoria esatta : calcolo RBF-FD e scrittura
        compute_RBF_FD = RBF_FD_phase==2
        @threads for thread_id = 1 : N_threads
            SP_temp     = SpacePartition_tData()
            RBF_FD_temp = RBF_FD_tData(RBF_parameters)
            chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
            for RBF_FD_node = chunk_ix_1 : chunk_ix_2
                if interpolation
                    for dim = 1 : 3
                        SP_temp.coords_node[dim] = query_locations[RBF_FD_node, dim]
                    end
                    nearest_node = find_nearest_node!(node_data, sp, SP_temp)
                    s_at_node = node_data.spacing[nearest_node]
                else
                    node = RBF_FD_centers[RBF_FD_node]
                    for dim = 1 : 3
                        SP_temp.coords_node[dim]  = node_data.xyz[node,dim]
                    end
                    s_at_node = node_data.spacing[node]
                end
                n_nodes_stencil_computed = RBF_FD_stencil!(s_at_node, RBF_parameters, node_data, boundary_data,
                                                           sp, RBF_FD_temp, SP_temp,
                                                           switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)

                # ora i coefficienti sono in RBF_FD_temp.RHS_temp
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
                        for i∂ = 1 : number_of_∂
                            sparse_data[neighbor_type].nzval[i∂][ptr_val] = RBF_FD_temp.RHS_temp[k,i∂]
                        end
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
            for i∂ = 1 : number_of_∂
                ∂Operators[i∂] = ∂Operator(sparse_from_CSC_data(sparse_data[1], i∂),
                                           sparse_from_CSC_data(sparse_data[2], i∂))
            end
        end
    end

    GC.gc()
    @printf("done\n")
    #display([pointer_from_objref(common_unknown.colptr);pointer_from_objref(common_unknown.rowval);pointer_from_objref(common_unknown.nzval)])
    return ∂Operators
end

function RBF_FD_interpolation(RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition, functionValues, query_locations_data)

    N_threads     = nthreads()
    interpolation = true

    j_is_unknown = .!node_data.is_boundary
    N_unknowns   = sum(  j_is_unknown)
    N_knowns     = sum(.!j_is_unknown)

    @printf("RBF-FD interpolation... ")
    query_locations    = query_locations_data
    #spacing_parameters = query_locations_data[2]
    N_RBF_FD_centers   = size(query_locations, 1)

    interpolatedFunction = zeros(N_RBF_FD_centers)

    @threads for thread_id = 1 : N_threads
        SP_temp                = SpacePartition_tData()
        RBF_FD_temp            = RBF_FD_tData(RBF_parameters)
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            for dim = 1 : 3
                SP_temp.coords_node[dim] = query_locations[RBF_FD_node, dim] #get_location(query_locations, ix_location, dim)
            end
            nearest_node = find_nearest_node!(node_data, sp, SP_temp)
            s_at_node = node_data.spacing[nearest_node]
            switch_to_interp_in_∇²_at_this_node = true
            compute_RBF_FD = true
            n_nodes_stencil_computed = RBF_FD_stencil!(s_at_node, RBF_parameters, node_data, boundary_data,
                                                        sp, RBF_FD_temp, SP_temp,
                                                        switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
            # ora i coefficienti sono in RBF_FD_temp.RHS_temp

            interpolatedValue = 0.0
            i∂ = 4 # interpolation
            for k = 1 : n_nodes_stencil_computed
                neighbor_node = SP_temp.list_neighbors[k]
                RBFFDcoefficient = RBF_FD_temp.RHS_temp[k,i∂]
                if node_data.is_boundary[neighbor_node]
                    boundaryNodeId = node_data.global2boundary_ix[neighbor_node]
                    interpolatedValue += RBFFDcoefficient * boundary_data.γ[boundaryNodeId]
                else
                    internalNodeId = node_data.global2internal_ix[neighbor_node]
                    interpolatedValue += RBFFDcoefficient * functionValues[internalNodeId]
                end
            end
            interpolatedFunction[RBF_FD_node] = interpolatedValue
        end
    end

    GC.gc()
    @printf("done\n")
    return interpolatedFunction
end


function RBF_FD_interpolation∂_∂n(RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition, functionValues, query_locations, normals)

    N_threads     = nthreads()
    j_is_unknown = .!node_data.is_boundary
    N_unknowns   = sum(  j_is_unknown)
    N_knowns     = sum(.!j_is_unknown)

    @printf("RBF-FD interpolation... ")

    #spacing_parameters = query_locations_data[2]
    N_RBF_FD_centers   = size(query_locations, 1)

    interpolatedFunction = zeros(N_RBF_FD_centers)

    @threads for thread_id = 1 : N_threads
        SP_temp                = SpacePartition_tData()
        RBF_FD_temp            = RBF_FD_tData(RBF_parameters)
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            for dim = 1 : 3
                SP_temp.coords_node[dim] = query_locations[RBF_FD_node, dim] #get_location(query_locations, ix_location, dim)
            end
            nearest_node = find_nearest_node!(node_data, sp, SP_temp)
            s_at_node = node_data.spacing[nearest_node]
            switch_to_interp_in_∇²_at_this_node = true
            compute_RBF_FD = true
            n_nodes_stencil_computed = RBF_FD_stencil!(s_at_node, RBF_parameters, node_data, boundary_data,
                                                        sp, RBF_FD_temp, SP_temp,
                                                        switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
            # ora i coefficienti sono in RBF_FD_temp.RHS_temp

            interpolatedValue = 0.0
            for k = 1 : n_nodes_stencil_computed
                neighbor_node = SP_temp.list_neighbors[k]
                for i∂ = 1:3
                    RBFFDcoefficient = RBF_FD_temp.RHS_temp[k,i∂]
                    ni∂ = normals[RBF_FD_node,i∂]
                    if node_data.is_boundary[neighbor_node]
                        boundaryNodeId = node_data.global2boundary_ix[neighbor_node]
                        interpolatedValue += (RBFFDcoefficient * boundary_data.γ[boundaryNodeId]) * ni∂
                    else
                        internalNodeId = node_data.global2internal_ix[neighbor_node]
                        interpolatedValue += (RBFFDcoefficient * functionValues[internalNodeId]) * ni∂
                    end
                end
            end
            interpolatedFunction[RBF_FD_node] = interpolatedValue
        end
    end

    GC.gc()
    @printf("done\n")
    return interpolatedFunction
end


function RBF_FD_get∂_∂n_onSubsetOfBoundary(RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition, functionValuesOnInternalNodes, boundarySubset)

    N_threads     = nthreads()

    @printf("RBF-FD interpolation... ")

    boundaryNodes   = node_data.xyz[node_data.is_boundary,:]
    boundarySpacing = node_data.spacing[node_data.is_boundary,:]

    query_locations = boundaryNodes[boundarySubset,:]
    spacing         = boundarySpacing[boundarySubset]
    normals         = node_data.boundary_normals[boundarySubset,:]

    N_RBF_FD_centers = sum(boundarySubset)

    ∂_∂n = zeros(N_RBF_FD_centers)

    @threads for thread_id = 1 : N_threads
        SP_temp                = SpacePartition_tData()
        RBF_FD_temp            = RBF_FD_tData(RBF_parameters)
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            for dim = 1 : 3
                SP_temp.coords_node[dim] = query_locations[RBF_FD_node, dim] #get_location(query_locations, ix_location, dim)
            end
            s_at_node = spacing[RBF_FD_node]
            switch_to_interp_in_∇²_at_this_node = true
            compute_RBF_FD = true
            n_nodes_stencil_computed = RBF_FD_stencil!(s_at_node, RBF_parameters, node_data, boundary_data,
                                                        sp, RBF_FD_temp, SP_temp,
                                                        switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
            # ora i coefficienti sono in RBF_FD_temp.RHS_temp

            interpolatedValue = 0.0
            for k = 1 : n_nodes_stencil_computed
                neighbor_node = SP_temp.list_neighbors[k]
                for i∂ = 1:3
                    RBFFDcoefficient = RBF_FD_temp.RHS_temp[k,i∂]
                    ni∂ = normals[RBF_FD_node, i∂]
                    if node_data.is_boundary[neighbor_node]
                        boundaryNodeId = node_data.global2boundary_ix[neighbor_node]
                        interpolatedValue += (RBFFDcoefficient * boundary_data.γ[boundaryNodeId]) * ni∂
                    else
                        internalNodeId = node_data.global2internal_ix[neighbor_node]
                        interpolatedValue += (RBFFDcoefficient * functionValuesOnInternalNodes[internalNodeId]) * ni∂
                    end
                end
            end
            ∂_∂n[RBF_FD_node] = interpolatedValue
        end
    end

    GC.gc()
    @printf("done\n")
    return query_locations, ∂_∂n
end

function getRBFFDNeighborIndices(RBF_parameters::RBF_FD_parameters, node_data::NodeData, sp::SpacePartition)
    @printf("RBF-FD indices... ")
    N_threads        = nthreads()

    N_total_nodes    = node_data.N_total_nodes
    n_local_nodes    = RBF_parameters.n_local_nodes
    neighborsIndices = zeros(Int32, N_total_nodes, n_local_nodes)
    @threads for thread_id = 1 : N_threads
        SP_temp = SpacePartition_tData()
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_total_nodes, N_threads, thread_id)
        for node = chunk_ix_1 : chunk_ix_2
            for dim = 1 : 3
                SP_temp.coords_node[dim]  = node_data.xyz[node,dim]
            end
            spacing_at_center = node_data.spacing[node]

            χ = 1.1 * 0.553 * cbrt( n_local_nodes )
            r_hypersphere = Float32( χ * spacing_at_center )
            n_found = 0
            while n_found < n_local_nodes
                n_found, boundaryNodes = NNS_ordered!(node_data, r_hypersphere, sp, SP_temp)
                if n_found == 0
                    r_hypersphere *= 2
                else
                    r_hypersphere *= Float32( 1.1 * cbrt( n_local_nodes / n_found ) )
                end
            end
            for j = 1 : n_local_nodes
                neighborsIndices[node,j] = SP_temp.list_neighbors[j]
            end
        end
    end
    @printf("done\n")
    return neighborsIndices
end

function RBF_FD_stencil_FixedNeighbors!(spacing_at_center, RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData,
                                        sp::SpacePartition, RBF_FD_temp::RBF_FD_tData, SP_temp::SpacePartition_tData, switch_to_interp_in_∇²_at_this_node)

    xyz = node_data.xyz
    n   = RBF_parameters.n_local_nodes
    n_stencil = n
    fill_is_Neumann!(RBF_FD_temp, node_data, boundary_data, SP_temp, n)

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
    ∂RBF_in_RHS!( RBF_FD_temp,                 ε, n_stencil, switch_to_interp_in_∇²_at_this_node)
    ∂poly_in_RHS!(RBF_FD_temp, RBF_parameters, ε, n_stencil, switch_to_interp_in_∇²_at_this_node)

    fact_M = RBF_FD_temp.fact_M
    size_matrix = n_stencil + RBF_parameters.m_poly_terms

    LDL_factorization!(fact_M,   M, size_matrix)
    solve_LDL!(        fact_M, RHS, size_matrix)

    RHS_temp  = RBF_FD_temp.RHS_temp
    RHS_temp .= RHS

    # riscalaggio per ε nodi Neumann
    for i = 1 : n_stencil
        if RBF_FD_temp.is_Neumann[i]
            for j_RHS = 1 : 5
                RHS_temp[i,j_RHS] /= ε
            end
        end
    end

    return n_stencil
end

function RBF_FD_FixedNeighbors(RBF_parameters::RBF_FD_parameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition,
                                neighborsIndices::Matrix{Int32}; boundary=false)
    
    N_threads    = nthreads()
    N_unknowns   = node_data.N_internal_nodes
    N_knowns     = node_data.N_boundary_nodes
    
    @printf("RBF-FD stencils... ")
    if boundary
        isRBFFDcenter =   node_data.is_boundary
        switch_to_interp_in_∇²_at_this_node = true
    else
        isRBFFDcenter = .!node_data.is_boundary
        switch_to_interp_in_∇²_at_this_node = false
    end
    RBF_FD_centers   = Int32.( findall(isRBFFDcenter) ) # indici globali dei nodi dove fare RBF-FD
    N_RBF_FD_centers = length(RBF_FD_centers)

    N_columns    = [ N_unknowns ; N_knowns ]
    CSC_pointers = [ zeros(Int32, N_threads, N_columns[i]) for i ∈ eachindex(N_columns) ]
    sparse_data  = Vector{SparseMatrixCSC_data}(undef, length(N_columns))

    number_of_∂ = 5
    ∂Operators  = Vector{∂Operator}(undef, number_of_∂)
    
    for RBF_FD_phase = 1 : 2 # conteggio vicini e allocazione memoria esatta : calcolo RBF-FD e scrittura
        @threads for thread_id = 1 : N_threads
            SP_temp     = SpacePartition_tData()
            RBF_FD_temp = RBF_FD_tData(RBF_parameters)
            chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
            for RBF_FD_node = chunk_ix_1 : chunk_ix_2
                node = RBF_FD_centers[RBF_FD_node]
                for dim = 1 : 3
                    SP_temp.coords_node[dim]  = node_data.xyz[node,dim]
                end
                for j = 1 : RBF_parameters.n_local_nodes
                    SP_temp.list_neighbors[j] = neighborsIndices[node,j]
                end
                if RBF_FD_phase == 2
                    s_at_node = node_data.spacing[node]
                    n_nodes_stencil_computed = RBF_FD_stencil_FixedNeighbors!(s_at_node, RBF_parameters, node_data, boundary_data,
                                                                               sp, RBF_FD_temp, SP_temp,
                                                                               switch_to_interp_in_∇²_at_this_node)
                end

                # ora i coefficienti sono in RBF_FD_temp.RHS_temp
                for k = 1 : RBF_parameters.n_local_nodes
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
                        for i∂ = 1 : number_of_∂
                            sparse_data[neighbor_type].nzval[i∂][ptr_val] = RBF_FD_temp.RHS_temp[k,i∂]
                        end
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
            for i∂ = 1 : number_of_∂
                ∂Operators[i∂] = ∂Operator(sparse_from_CSC_data(sparse_data[1], i∂),
                                           sparse_from_CSC_data(sparse_data[2], i∂))
            end
        end
    end

    GC.gc()
    @printf("done\n")
    return ∂Operators
end