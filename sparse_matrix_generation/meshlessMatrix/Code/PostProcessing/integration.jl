# Surface integral over triangulation
# 6 points per triangle, degree 4
function coordinates_weights_6_4()
    # weights, 3(w1+w2)=1
    r = sqrt(10)
    c = [ ( 620 + sqrt( 213125 - 53320*r ) ) / 3720
          ( 620 - sqrt( 213125 - 53320*r ) ) / 3720 ]

    # triangular coordinates
    s = sqrt(2/5)
    g = [ ( 8-r + sqrt( 38-44*s ) ) / 18
          ( 8-r - sqrt( 38-44*s ) ) / 18 ]

    function λti(type, i) # type=1:2, i=1:3
        gt   = g[type]
        λ    = gt*[1,1,1]
        λ[i] = 1 - 2*gt
        return λ
    end
    λ = [ λti(type, i) for type=1:2, i=1:3 ]
    w = [   c[type]    for type=1:2, i=1:3 ]
    return λ[:], w[:]
end

function integral_6_4(node_data, triangulation, RBF_parameters, boundary_data, space_partition, geometry_parameters)
    λ, w = coordinates_weights_6_4()
    N_points_per_triangle = length(w)

    # Surface integral = ∬_triangleT f(x,y,z) * |∇g| / |∇g·nT| dT
    #   g(x,y,z)=0 is the implicit surface, nT is the triangle T normal
    N_triangles = size(triangulation, 2)
    v      = [ zeros(Float32,3) for vertex=1:3 ]
    v_temp = deepcopy(v)
    nT     = copy(v[1])
    x      = copy(v[1])
    ∇g     = copy(v[1])

    # Interpolation points
    # poi rifare senza arrays (multiple dispatch in RBF_FD_stencil)
    N_points_interpolation = N_triangles * N_points_per_triangle
    xyz_interpolation = zeros(Float32, N_points_interpolation, 3)
    v_interpolation   = zeros(Float32, N_points_interpolation, 3)
    ix_point          = 0

    area_tot = 0f0
    for tri = 1 : N_triangles
        for vertex = 1 : 3
            node = triangulation[vertex,tri]
            for dim = 1 : 3
                v[vertex][dim] = node_data.xyz[node,dim]
            end
        end
        # normal vector of triangle and its area = length(cross_2_edges)/2
        cross_triangle!(v_temp, v)
        nT       .= v_temp[1]
        norm_nT   = norm3(nT)
        nT      ./= norm_nT
        area_tri  = norm_nT/2
        for inner = 1 : N_points_per_triangle
            x .= 0
            for vertex = 1 : 3
                for dim = 1 : 3
                    x[dim] += λ[inner][vertex]*v[vertex][dim]
                end
            end
            project_along_nT!(x, nT, geometry_parameters)  # per ora vale solo sulla superficie implicita
            compute_gradient!(∇g, x, geometry_parameters)  # per ora vale solo sulla superficie implicita
            wi = area_tri * w[inner] * norm3(∇g) / abs(dot3(∇g, nT))
            area_tot += wi
            ∇g .*= wi / norm3(∇g)
            ix_point += 1
            for dim = 1 : 3
                xyz_interpolation[ix_point,dim] = x[dim]
                v_interpolation[ix_point,dim]   = -∇g[dim] # n = -∇g/|∇g|
            end
        end
    end
    ∂ = RBF_FD(RBF_parameters, node_data, boundary_data, space_partition, xyz_interpolation)
    A_unknown = v_interpolation[:,1]' * ∂[1].A_unknown +
                v_interpolation[:,2]' * ∂[2].A_unknown +
                v_interpolation[:,3]' * ∂[3].A_unknown

    A_known   = v_interpolation[:,1]' * ∂[1].A_known +
                v_interpolation[:,2]' * ∂[2].A_known +
                v_interpolation[:,3]' * ∂[3].A_known

    #write_array(xyz_interpolation,"Code/MATLAB/visualization/xyz_int.dat")
    return (A_unknown=A_unknown, A_known=A_known), area_tot
end

# Integrale su sezioni ortogonali a x, fatto male
# 1D coordinate along y and z
function λ_plane_cartesian_points_inside(Nλ)
    λ = range(0, 1, length=Nλ+1)
    return ( λ[1:end-1] + λ[2:end] ) / 2
end

# starting coarse distribution
function yz_plane_cartesian_points_inside(xp, geometry_parameters, N_points)
    xp   = Float32(xp)
    N_in = 0
    Nλ   = 10
    matrix_in = []
    while N_in < N_points
        λ = λ_plane_cartesian_points_inside(Nλ)
        matrix_in = falses(Nλ, Nλ)
        for i ∈ eachindex(λ)
            for j ∈ eachindex(λ)
                yp = Float32(λ[i])
                zp = Float32(λ[j])
                l = getDistance(xp, yp, zp, geometry_parameters)
                matrix_in[i,j] = l > 0
            end
        end
        N_in = sum(matrix_in)
        Nλ  += trunc(Int, Nλ/2)
    end
    return matrix_in
end

# Adds points to include boundaries
function limit(i, i_max)
    if i<1     ; i = 1     ; end
    if i>i_max ; i = i_max ; end
    return i
end
function add_points(matrix_in)
    matrix_out = deepcopy(matrix_in)
    Nx = size(matrix_in, 1) # quadrata
    for i ∈ axes(matrix_in, 1)
        for j ∈ axes(matrix_in, 2)
            if matrix_in[i,j]
                matrix_out[limit(i+1, Nx),j] = true
                matrix_out[limit(i-1, Nx),j] = true
                matrix_out[i,limit(j+1, Nx)] = true
                matrix_out[i,limit(j-1, Nx)] = true
            end
        end
    end
    return matrix_out
end

function yz_plane_points_inside(xp, geometry_parameters, spacing_parameters, N_points_target)
    N_points = 100
    M = yz_plane_cartesian_points_inside(xp, geometry_parameters, N_points)
    M = add_points(M)
    N_points = sum(M)
    while N_points < N_points_target/2
        MM = [ M M ; M M ]
        MM .= false
        MM[1:2:end,1:2:end] .= M
        MM[1:2:end,2:2:end] .= M
        MM[2:2:end,1:2:end] .= M
        MM[2:2:end,2:2:end] .= M
        M = MM
        N_points = sum(M)
    end
    λ   = λ_plane_cartesian_points_inside( size(M,1) )
    xyz = zeros(Float32, N_points, 3)
    xyz[:,1] .= xp
    ix = 0
    for i ∈ axes(M, 1)
        for j ∈ axes(M, 2)
            if M[i,j]
                ix += 1
                xyz[ix,2] = λ[i]
                xyz[ix,3] = λ[j]
            end
        end
    end
    spacing_layer = 0f0
    h = λ[2] - λ[1]
    return keep_inside_nodes(xyz, spacing_layer, geometry_parameters, spacing_parameters), h
end


function full_field_integral(f_internal, f_boundary, node_data) # attenzione, non è integrale scalato giusto: scala con s^3
    I_f = zero( f_internal[1] )
    for node ∈ 1 : node_data.N_total_nodes
        w_node = node_data.spacing[node]^3
        if node_data.is_boundary[node]
            boundary_node = node_data.global2boundary_ix[node]
            I_f += (w_node / 2) * f_boundary[boundary_node]
        else
            internal_node = node_data.global2internal_ix[node]
            I_f += w_node * f_internal[internal_node]
        end
    end
    return I_f
end
