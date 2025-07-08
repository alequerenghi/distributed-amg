## STRUCT parameters for RBF-FD
struct RBF_FD_parameters
                  P_poly_degree::Int
                   m_poly_terms::Int
                  n_local_nodes::Int
                 ε_adimensional::Float64
                      poly_base::Vector{Exponents}
                    ∂_poly_base::Vector{Vector{Int}}
end

function RBF_FD_parameters(P; n_to_m=2, ε_adimensional=0.4)
    poly_base, ∂_poly_base = poly_base_and_∂(P)
    m = length(poly_base)
    n = trunc(Int, n_to_m*m)
    return RBF_FD_parameters(P, m, n, ε_adimensional,
        poly_base, ∂_poly_base)
end

function RBF_FD_parameters(; n=19, ε_adimensional=0.1)
    P = 0
    poly_base, ∂_poly_base = poly_base_and_∂(P)
    m = length(poly_base)
    return RBF_FD_parameters(P, m, n, ε_adimensional, poly_base, ∂_poly_base)
end
