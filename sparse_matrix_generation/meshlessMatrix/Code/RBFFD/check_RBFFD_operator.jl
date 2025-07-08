function check_operator(∂, RBF_parameters, node_data, boundary_data; show_errors=false)
    is_boundary = node_data.is_boundary
    xyz_b       = Float64.( node_data.xyz[  is_boundary,:] )
    xyz_i       = Float64.( node_data.xyz[.!is_boundary,:] )
    normals_b   = Float64.( node_data.boundary_normals )

    # Renormalization of normals. It has to be done otherwise double precision is lost
    norm_normals_b = sqrt.(normals_b[:,1].^2 + normals_b[:,2].^2 + normals_b[:,3].^2)
    for dim = 1:3
        normals_b[:,dim] ./= norm_normals_b
    end

    # Test for polynomials up to degree P and one non polynomial function (exp)
    N_poly_base = length(RBF_parameters.poly_base)
    N_test_functions = N_poly_base + 1 # poly base + 1 non polynomial function
    for poly_term = 1 : N_test_functions
        poly_test_function = poly_term ≤ N_poly_base
        if poly_test_function
            # Differential operators on polynomial base
            e   = RBF_parameters.poly_base[poly_term]
            m   = Monomial(e)
            ∇m  = [ ∂_∂dim_monomial(dim, m) for dim=1:3 ]
            ∇²m = ∇²_monomial(m)
            eval_monomials_xyz(x,y,z,      mon::Monomial        ) = mon.coefficient * ( x.^mon.exponents[1] ) .* ( y.^mon.exponents[2] ) .* ( z.^mon.exponents[3] )
            eval_monomials_xyz(x,y,z,monomials::Vector{Monomial}) = sum([ eval_monomials_xyz(x,y,z,m) for m ∈ monomials ])
            f_poly(xyz)      = eval_monomials_xyz(xyz[:,1], xyz[:,2], xyz[:,3],  m     )
            ∇f_poly(xyz,dim) = eval_monomials_xyz(xyz[:,1], xyz[:,2], xyz[:,3], ∇m[dim])
            ∇²f_poly(xyz)    = eval_monomials_xyz(xyz[:,1], xyz[:,2], xyz[:,3], ∇²m    )
        else
            # Exponential
            f_non_poly(xyz)      = exp.(xyz[:,1]+xyz[:,2]+xyz[:,3])
            ∇f_non_poly(xyz,dim) =   f(xyz)
            ∇²f_non_poly(xyz)    = 3*f(xyz)
        end
        f   = poly_test_function ? f_poly   : f_non_poly
        ∇f  = poly_test_function ? ∇f_poly  : ∇f_non_poly
        ∇²f = poly_test_function ? ∇²f_poly : ∇²f_non_poly

        show(f)

        f_i   = f(xyz_i)
        ∂f_∂n = sum([ ∇f(xyz_b,dim) .* normals_b[:,dim] for dim=1:3 ])
        γ     = boundary_data.α .* f(xyz_b) + boundary_data.β .* ∂f_∂n

        error_norm(v) = maximum(abs.(v)) #norm(v) / sqrt(length(v))
        for dim_∇ = 1 : 3
            ∇_RBF = ∂[dim_∇].A_unknown * f_i + ∂[dim_∇].A_known * γ
            ∇_ex  = ∇f(xyz_i, dim_∇)
            error_∇ = error_norm(∇_RBF-∇_ex)
            throw_error = error_∇ > 1e-4
            if show_errors || throw_error
                @printf("Max absolute error ∂/∂x%d = %.2e\n", dim_∇, error_∇)
            end
            if throw_error
                message = @sprintf("Too large error in ∂/∂x%d", dim_∇)
                error(message)
            end

        end
        ∇²_RBF = ∂[4].A_unknown * f_i + ∂[4].A_known * γ
        ∇²_ex  = ∇²f(xyz_i)
        error_∇² = error_norm(∇²_RBF-∇²_ex)
        throw_error = error_∇² > 1e-2
        if show_errors || throw_error
            @printf("Max absolute error ∇²    = %.2e\n", error_∇²)
        end
        if throw_error
            message = "Too large error in ∇²"
            error(message)
        end
    end
    return nothing
end
