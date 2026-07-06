## STRUCT parameters for RBF-FD
struct RBFFDparameters
                  P_poly_degree::Int
                   m_poly_terms::Int
                  n_local_nodes::Int
                 ε_adimensional::Float64
                      poly_base::Vector{Exponents}
                    ∂_poly_base::Vector{Vector{Int}}
    function RBFFDparameters(; P, n_to_m=2, ε_adimensional=0.3)
        poly_base, ∂_poly_base = poly_base_and_∂(P)
        m = length(poly_base)

        # if pure RBF (no poly) on stencil with n nodes => set P = -n
        n = P ≥ 0 ? trunc(Int, n_to_m*m) : -P_poly_degree
        new(P, m, n, ε_adimensional, poly_base, ∂_poly_base)
    end
end
