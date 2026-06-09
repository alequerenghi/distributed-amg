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
    function RBF_FD_tData(RBF_parameters::RBFFDparameters)
        n = RBF_parameters.n_local_nodes
        m = RBF_parameters.m_poly_terms
        dim_M         = n+m
        M             = zeros(dim_M, dim_M)
        fact_M        = zeros(dim_M, dim_M)
        RHS           = zeros(dim_M, 4)
        RHS_temp      = zeros(dim_M, 4)
        Δx            = zeros(2)
        list_Δx       = zeros(n, 2)
        list_normals  = zeros(n, 2)
        is_Neumann    = BitVector(undef, n)
        e             = zeros(Int, 2)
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
    for dim = 1 : 2
        r² += x[i,dim]^2
    end
    return r²
end

function squared_distance_nodes(x, i, j)
    r² = 0.0
    for dim = 1 : 2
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
                    for dim = 1:2
                        Δx = RBF_FD_temp.list_Δx[i,dim] - RBF_FD_temp.list_Δx[j,dim]
                        dot_product_i += Δx*RBF_FD_temp.list_normals[i,dim]
                        dot_product_j += Δx*RBF_FD_temp.list_normals[j,dim]
                        dot_product_n += RBF_FD_temp.list_normals[i,dim] * RBF_FD_temp.list_normals[j,dim]
                    end
                    M[i,j] = M[j,i] = (ε²/ϕ^3)*dot_product_i*dot_product_j - (1/ϕ)*dot_product_n ### RIFARE PER PHS
                else # solo una riga o una colonna Neumann
                    dot_direction = 0.0
                    normal_index = Neumann_j ? j : i
                    for dim = 1 : 2
                        # Δx = x_evaluation(i) - x_neighbor(j)
                        Δx = RBF_FD_temp.list_Δx[i,dim] - RBF_FD_temp.list_Δx[j,dim]
                        dot_direction += Δx * RBF_FD_temp.list_normals[normal_index,dim]
                    end
                    if Neumann_j
                        # because I need ∂₂\∂n, i.e., with respect to x_neighbor(j) coordinates, which has negative sign in Δx
                        dot_direction *= -1
                    end
                    M[i,j] = M[j,i] = (ε/ϕ)*dot_direction  ###CONTROLLA PHS
                end
            end
        end
    end
    return nothing
end

function poly_2D(Δx, e::Exponents)
    poly = 1.0
    for dim = 1 : 2
        if e[dim] > 0 ; poly *= Δx[dim] ^ e[dim] ; end
        if e[dim] < 0 ; poly *= 0.0              ; end
    end
    return poly
end

function ∂poly_2D(Δx, e::Exponents, dim_∂, e_temp::Exponents)
    factor  = e[dim_∂]
    e_temp .= e
    e_temp[dim_∂] -= 1
    return factor * poly_2D(Δx, e_temp)
end

function poly_in_M!(RBF_FD_temp::RBF_FD_tData, RBF_parameters::RBFFDparameters, ε, n)
    M            = RBF_FD_temp.M
    poly_base    = RBF_parameters.poly_base
    m_poly_terms = RBF_parameters.m_poly_terms

    Δx = RBF_FD_temp.Δx
    shift_RBF_indices = n
    for i = 1 : n
        for dim = 1 : 2
            Δx[dim] = ε * RBF_FD_temp.list_Δx[i,dim]
        end
        for poly_term = 1 : m_poly_terms
            j = poly_term + shift_RBF_indices
            if RBF_FD_temp.is_Neumann[i]
                dot_direction = 0.0
                for dim = 1 : 2
                    dot_direction += ∂poly_2D(Δx, poly_base[poly_term], dim, RBF_FD_temp.e) * RBF_FD_temp.list_normals[i,dim]
                end
                M[i,j] = dot_direction # parte d/dn divisa per ε
            else
                M[i,j] = poly_2D(Δx, poly_base[poly_term])
            end
            M[j,i] = M[i,j]
        end
    end
    return nothing
end

# ∂ϕ\∂ξ_dim
function ∂RBF(RBF_FD_temp::RBF_FD_tData, neighbor_node, ε, ϕ, dim)  ## DA CAMBIARE PER PHS
    # Here I need ∂RBF\∂x_center
    # but list_Δx = x_neighbor_node - x_center_stencil => the minus sign
    Δx = -RBF_FD_temp.list_Δx[neighbor_node,dim]
    return Δx * ε^2 / ϕ ##QUI
end

# ∇²ϕ rispetto ξ_dims
function ∇²RBF(ε, ϕ)
    return ε^2 * (1/ϕ^3 + 1/ϕ)
end

function ∇⁴RBF(ε, ϕ) 
    return ε^4 * (1/ϕ^3 + 6/ϕ^5 - 15/ϕ^7)
end

function ∂RBF_in_RHS!(RBF_FD_temp::RBF_FD_tData, ε, n, switch_to_interp_in_∇²_at_this_node)
    RHS = RBF_FD_temp.RHS
    ε²  = ε * ε
    for i = 1 : n
        r² = squared_distance_nodes(RBF_FD_temp.list_Δx, i)
        ϕ  = RBF(ε², r²)

        dot_product_i = 0.0
        if RBF_FD_temp.is_Neumann[i]
            for dim = 1:2
                # dot_product_i = (x₁-x₂)⋅ n where x₁ = x_center_stencil, x₂ = x_neighbor, n = normal at neighbor i
                # remember list_Δx = x_neighbor - x_center_stencil => the minus sign
                dot_product_i += -RBF_FD_temp.list_Δx[i,dim] * RBF_FD_temp.list_normals[i,dim]
            end
        end

        for ix_RHS = 1 : 2 # ∇ => ∂(base)\∂ξ_dim, dim = ix_RHS, at stencil center 
            if RBF_FD_temp.is_Neumann[i]
                # ∂( (1/ε)∂₂ϕ\∂n )\∂ξ_dim
                #               - # MODIFICARE
                RHS[i,ix_RHS] = -(ε/ϕ)^3 * RBF_FD_temp.list_Δx[i,ix_RHS]*dot_product_i - ε/ϕ * RBF_FD_temp.list_normals[i,ix_RHS]
            else
                # ∂ϕ\∂ξ_dim
                RHS[i,ix_RHS] = ∂RBF(RBF_FD_temp, i, ε, ϕ, ix_RHS)
            end
        end

        ix_RHS = 3 # ∇² or interpolation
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
                RHS[i,ix_RHS] = (ε/ϕ)^3 * (1 + 3/ϕ^2) * dot_product_i 
            else
                RHS[i,ix_RHS] = ∇²RBF(ε, ϕ)               
            end
        end

        ix_RHS = 4
        if RBF_FD_temp.is_Neumann[i]
            RHS[i,ix_RHS] = 3*(ε/ϕ)^5 * (1 + 10/ϕ^2 - 35/ϕ^4) * dot_product_i 
        else
            RHS[i,ix_RHS] = ∇⁴RBF(ε, ϕ)               
        end
    end
    return nothing
end

function ∂poly_in_RHS!(RBF_FD_temp::RBF_FD_tData, RBF_parameters::RBFFDparameters, ε, n, switch_to_interp_in_∇²_at_this_node)
    RHS          = RBF_FD_temp.RHS
    m_poly_terms = RBF_parameters.m_poly_terms
    shift_RBF_indices = n

    # first derivatives ∂
    for ix_RHS = 1 : 2
        for poly_term = 1 : m_poly_terms
            i = poly_term + shift_RBF_indices
            RHS[i,ix_RHS] = ε * RBF_parameters.∂_poly_base[ix_RHS][poly_term]
        end
    end

    # ∇², second derivatives ∂
    ix_RHS = 3
    if switch_to_interp_in_∇²_at_this_node
        if m_poly_terms > 0
            i = 1 + shift_RBF_indices
            RHS[i,ix_RHS] = 1
            # gli altri termini sono già tutti 0 prchè RHS è azzerato ogni volta
        end
    else
        # for ∂_id = 3
            for poly_term = 1 : m_poly_terms
                i = poly_term + shift_RBF_indices
                coefficient = RBF_parameters.∂_poly_base[ix_RHS][poly_term] # [∂_id][poly_term]
                RHS[i,ix_RHS] += ε^2 * coefficient # occhio al += (sommo due operatori)
            end
        # end
    end

    ix_RHS = 4
    for poly_term = 1 : m_poly_terms
        i = poly_term + shift_RBF_indices
        coefficient = RBF_parameters.∂_poly_base[ix_RHS][poly_term]
        RHS[i,ix_RHS] += ε^4 * coefficient 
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

function RBF_FD_stencil!(x, y, radius,
                         RBF_parameters::RBFFDparameters, node_data::NodeData, boundary_data::BoundaryData,
                         sp::SpacePartition,
                         RBF_FD_temp::RBF_FD_tData, SP_temp::SpacePartition_tData, switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)

    xy = node_data.xy
    n  = RBF_parameters.n_local_nodes

    nFound = updateNNearestNeighbors!(x, y, n, xy, radius, sp, SP_temp)
    fill_is_Neumann!(RBF_FD_temp, node_data, boundary_data, SP_temp, n)
    firstNeighbor = SP_temp.list_neighbors[1]
    spacing_at_center = node_data.spacing[firstNeighbor]

    if compute_RBF_FD
        Δx  = RBF_FD_temp.Δx
        for i = 1 : n
            neighbor_node = SP_temp.list_neighbors[i]

                RBF_FD_temp.list_Δx[i,1]  = Float64( xy[neighbor_node,1] ) - x
                RBF_FD_temp.list_Δx[i,2]  = Float64( xy[neighbor_node,2] ) - y

            if RBF_FD_temp.is_Neumann[i]
                boundary_neighbor_node = node_data.global2boundary_ix[neighbor_node]
                norm_Δx = 0.0
                for dim = 1 : 2
                    Δx[dim] = Float64( node_data.boundary_normals[boundary_neighbor_node,dim] )
                    norm_Δx += Δx[dim]^2
                end
                Δx ./= sqrt(norm_Δx)

                for dim = 1 : 2
                    RBF_FD_temp.list_normals[i,dim] = Δx[dim]
                end
            end
        end
        ε = Float64(RBF_parameters.ε_adimensional / spacing_at_center)

        M  = RBF_FD_temp.M
        M .= 0
        RBF_in_M!( RBF_FD_temp,                 ε, n)
        poly_in_M!(RBF_FD_temp, RBF_parameters, ε, n)

        RHS  = RBF_FD_temp.RHS
        RHS .= 0
        ∂RBF_in_RHS!( RBF_FD_temp,                 ε, n, switch_to_interp_in_∇²_at_this_node)
        ∂poly_in_RHS!(RBF_FD_temp, RBF_parameters, ε, n, switch_to_interp_in_∇²_at_this_node)

        
        fact_M = RBF_FD_temp.fact_M
        size_matrix = n + RBF_parameters.m_poly_terms

        LDL_factorization!(fact_M,   M, size_matrix)
        solve_LDL!(        fact_M, RHS, size_matrix)

        RBF_FD_temp.RHS_temp .= RHS
        
        # riscalaggio per ε nodi Neumann
        n_RHS = 4
        for i = 1 : n
            if RBF_FD_temp.is_Neumann[i]
                for j_RHS = 1 : n_RHS
                    RBF_FD_temp.RHS_temp[i,j_RHS] /= ε
                end
            end
        end

    end
    return n
end

function RBFFD(RBF_parameters::RBFFDparameters, node_data::NodeData, boundary_data::BoundaryData)
#    print("RBF-FD stencils: ")

    N_threads  = nthreads()
    N_unknowns = node_data.N_internal_nodes
    N_knowns   = node_data.N_boundary_nodes
    N_RBF_FD_centers = N_unknowns

    N_columns    = [ N_unknowns ; N_knowns ]
    CSC_pointers = [ zeros(Int32, N_threads, N_columns[i]) for i ∈ eachindex(N_columns) ]
    sparse_data  = Vector{SparseMatrixCSC_data}(undef, length(N_columns))

    number_of_∂ = 4
    differentialOperators  = DifferentialOperators(undef, number_of_∂)
    sp = node_data.spacePartition
    for RBF_FD_phase = 1 : 2 # conteggio vicini e allocazione memoria esatta : calcolo RBF-FD e scrittura
        compute_RBF_FD = RBF_FD_phase==2
        @threads for thread_id = 1 : N_threads
            SP_temp     = sp.cache[thread_id]
            RBF_FD_temp = RBF_FD_tData(RBF_parameters)

            chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
            for RBF_FD_node = chunk_ix_1 : chunk_ix_2
                node = node_data.internal2global_ix[RBF_FD_node]
                s_at_node = node_data.spacing[node]
                radius = 1.1f0 * get2DRadiusMultiplier(RBF_parameters.n_local_nodes) * s_at_node
                switch_to_interp_in_∇²_at_this_node = false
                n_nodes_stencil_computed = RBF_FD_stencil!(node_data.xy[node,1], node_data.xy[node,2], radius, RBF_parameters, node_data, boundary_data, sp,
                                                           RBF_FD_temp, SP_temp, switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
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
                if (thread_id == 1) & (RBF_FD_phase == 2)
                    doneWork  = RBF_FD_node - chunk_ix_1
                    totalWork = chunk_ix_2 - chunk_ix_1
                    progressBar(doneWork, totalWork)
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
                differentialOperators[i∂] = DifferentialOperator(sparse_from_CSC_data(sparse_data[1], i∂),
                                           sparse_from_CSC_data(sparse_data[2], i∂))
            end
        end
    end

    GC.gc()
#    println("> done.")
    return differentialOperators
end

function RBFFDinterpolation!(outputValuesOnQuerylocations::Vector, RBF_parameters::RBFFDparameters, node_data::NodeData, boundary_data::BoundaryData, valuesOnInternalNodes::Vector, queryLocations::Matrix)
#    print("RBF-FD interpolation: ")

    N_threads = nthreads()
    N_RBF_FD_centers = size(queryLocations, 1)
    #outputValuesOnQuerylocations = zeros(N_RBF_FD_centers)
    compute_RBF_FD = true
    switch_to_interp_in_∇²_at_this_node = true
    sp = node_data.spacePartition

    @threads for thread_id = 1 : N_threads
        SP_temp     = sp.cache[thread_id]
        RBF_FD_temp = RBF_FD_tData(RBF_parameters)
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            radius = getCellSpaceInversionInitialRadius(sp)
            n_nodes_stencil_computed = RBF_FD_stencil!(queryLocations[RBF_FD_node,1], queryLocations[RBF_FD_node,2], radius,
                                                       RBF_parameters, node_data, boundary_data, sp,
                                                       RBF_FD_temp, SP_temp, switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
            # ora i coefficienti sono in RBF_FD_temp.RHS_temp

            thisValue = 0.0
            for k = 1 : n_nodes_stencil_computed
                neighbor_node = SP_temp.list_neighbors[k]
                coefficient = RBF_FD_temp.RHS_temp[k,3]
                if node_data.is_boundary[neighbor_node]
                    boundaryNodeIndex = node_data.global2boundary_ix[neighbor_node]
                    thisValue += coefficient * boundary_data.γ[boundaryNodeIndex]
                else
                    internalNodeIndex = node_data.global2internal_ix[neighbor_node]
                    thisValue += coefficient * valuesOnInternalNodes[internalNodeIndex]
                end
            end
            outputValuesOnQuerylocations[RBF_FD_node] = thisValue

            if thread_id == 1
                doneWork  = RBF_FD_node - chunk_ix_1
                totalWork = chunk_ix_2 - chunk_ix_1
                progressBar(doneWork, totalWork)
            end
        end
    end

    GC.gc()
#    println("> done.")
    return nothing
end

function RBFFDinterpolation(RBF_parameters::RBFFDparameters, node_data::NodeData, boundary_data::BoundaryData, valuesOnInternalNodes::Vector, queryLocations::Matrix)
    N_RBF_FD_centers = size(queryLocations, 1)
    outputValuesOnQuerylocations = zeros(N_RBF_FD_centers)
    RBFFDinterpolation!(outputValuesOnQuerylocations, RBF_parameters, node_data, boundary_data, valuesOnInternalNodes, queryLocations)
    return outputValuesOnQuerylocations
end

function updateRBFFDinterpolationGradientDescent!(RBF_parameters::RBFFDparameters, node_data::NodeData, boundary_data::BoundaryData, valuesOnInternalNodes::Vector, queryLocations::Matrix)
    N_threads = nthreads()
    N_RBF_FD_centers = size(queryLocations, 1)
    #outputValuesOnQuerylocations = zeros(N_RBF_FD_centers)
    compute_RBF_FD = true
    switch_to_interp_in_∇²_at_this_node = true
    sp = node_data.spacePartition

    @threads for thread_id = 1 : N_threads
        SP_temp     = sp.cache[thread_id]
        RBF_FD_temp = RBF_FD_tData(RBF_parameters)
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
        values = zeros(3)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            radius = getCellSpaceInversionInitialRadius(sp)
            n_nodes_stencil_computed = RBF_FD_stencil!(queryLocations[RBF_FD_node,1], queryLocations[RBF_FD_node,2], radius,
                                                       RBF_parameters, node_data, boundary_data, sp,
                                                       RBF_FD_temp, SP_temp, switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
            # ora i coefficienti sono in RBF_FD_temp.RHS_temp

            values .= 0
            for k = 1 : n_nodes_stencil_computed
                neighbor_node = SP_temp.list_neighbors[k]
                for valueIndex = eachindex(values)
                    coefficient = RBF_FD_temp.RHS_temp[k,valueIndex]
                    if node_data.is_boundary[neighbor_node]
                        boundaryNodeIndex = node_data.global2boundary_ix[neighbor_node]
                        values[valueIndex] += coefficient * boundary_data.γ[boundaryNodeIndex]
                    else
                        internalNodeIndex = node_data.global2internal_ix[neighbor_node]
                        values[valueIndex] += coefficient * valuesOnInternalNodes[internalNodeIndex]
                    end
                end
            end
            gx = values[1]
            gy = values[2]
            value = values[3]
            squaredNormGradient = gx^2 + gy^2
            gain = 1 - 0.5 * value^2
            λ = -gain*value / squaredNormGradient
            totalDisplacement = λ * sqrt(squaredNormGradient)

            nearestNode = SP_temp.list_neighbors[1]
            nearestSpacing = node_data.spacing[nearestNode]
            maxAllowedDisplacement = 0.5 * nearestSpacing
            if isfinite(λ)
                if totalDisplacement > maxAllowedDisplacement
                    λ *= maxAllowedDisplacement / totalDisplacement
                end
            else
                smallDisplacement = 0.1 * nearestSpacing
                λ = smallDisplacement
                randomAngle = 2*pi*rand()
                gx = cos(randomAngle)
                gy = sin(randomAngle)
            end
            queryLocations[RBF_FD_node, 1] += λ*gx
            queryLocations[RBF_FD_node, 2] += λ*gy
        end
    end
    return nothing
end

#=
function RBF_FD_interpolation_derivatives(RBF_parameters::RBFFDparameters, node_data::NodeData, boundary_data::BoundaryData, sp::SpacePartition, inputValues, new_locations)

    N_threads = nthreads() #da modificare

    N_RBF_FD_centers   = size(new_locations, 1)

    outputValues = zeros(N_RBF_FD_centers)
    outputValues_gx = zeros(N_RBF_FD_centers)
    outputValues_gy = zeros(N_RBF_FD_centers)

    compute_RBF_FD = true
    @threads for thread_id = 1 : N_threads

        # Allocazione variabili di lavoro
        SP_temp                = SpacePartition_tData()
        RBF_FD_temp            = RBF_FD_tData(RBF_parameters)

        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_RBF_FD_centers, N_threads, thread_id)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            for dim = 1 : 2
                SP_temp.coords_node[dim] = new_locations[RBF_FD_node, dim] #get_location(query_locations, ix_location, dim)
            end
            # compute_ni_direction!(SP_temp.ni_direction, SP_temp.coords_node)
            #s_at_node, k_at_node = spacing_function(SP_temp.coords_node[1], SP_temp.coords_node[2], SP_temp.coords_node[3], spacing_parameters__P)
            nearest_node = find_nearest_node!(node_data, boundary_data, sp, cell_subdivisions__P, RBF_FD_temp, SP_temp)
            s_at_node = node_data.spacing[nearest_node]
            
            switch_to_interp_in_∇²_at_this_node = true
            n_nodes_stencil_computed = RBF_FD_stencil!(s_at_node,
                                                        RBF_parameters, node_data, boundary_data,
                                                        sp,
                                                        RBF_FD_temp, SP_temp, switch_to_interp_in_∇²_at_this_node, compute_RBF_FD)
            # ora i coefficienti sono in RBF_FD_temp.RHS_temp
            thisValue = 0.0
            thisValue_gx = 0.0
            thisValue_gy = 0.0

            for k = 1 : n_nodes_stencil_computed
                neighbor_node = SP_temp.list_neighbors[k]
                coefficient = RBF_FD_temp.RHS_temp[k,3]
                coefficient_gx = RBF_FD_temp.RHS_temp[k,1]
                coefficient_gy = RBF_FD_temp.RHS_temp[k,2]

                if node_data.is_boundary[neighbor_node]
                    j_neighbor_node = node_data.global2boundary_ix[neighbor_node]
                    thisValue += coefficient * boundary_data.γ[j_neighbor_node]
                    thisValue_gx += coefficient_gx * boundary_data.γ[j_neighbor_node]
                    thisValue_gy += coefficient_gy * boundary_data.γ[j_neighbor_node]
                else
                    j_neighbor_node = node_data.global2internal_ix[neighbor_node]
                    thisValue += coefficient * inputValues[j_neighbor_node]
                    thisValue_gx += coefficient_gx * inputValues[j_neighbor_node]
                    thisValue_gy += coefficient_gy * inputValues[j_neighbor_node]
                end
            end
            outputValues[RBF_FD_node] = thisValue
            outputValues_gx[RBF_FD_node] = thisValue_gx
            outputValues_gy[RBF_FD_node] = thisValue_gy
        end
    end

#    #@printf("done\n")
    return outputValues, outputValues_gx, outputValues_gy
end

=#
