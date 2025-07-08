## Monomial for polynomial part
#    c * ( x^ex * y^ey * z^ez )
#    ex, ey, ez ≥ 0
#    coefficient => c                (scalar)
#    exponents   => [ ex ; ey ; ez ] (vector)
const Exponents = Vector{Int}
mutable struct Monomial
    coefficient::Int
      exponents::Exponents
end
Monomial(e::Exponents) = Monomial(1, e) # coefficient = 1

function Base.iszero(m::Monomial)
    return iszero(m.coefficient)
end
function isconstant(m::Monomial)
    return all(m.exponents .== 0)
end
function eval_at_0(m::Monomial)
    return isconstant(m) ? m.coefficient : zero(m.coefficient)
end
function eval_at_0(monomials::Vector{Monomial})
    return sum([ eval_at_0(m) for m ∈ monomials ])
end

## Polynomial base: vector of exponents
# Example with poly_degree = 1
# julia> poly_base_3D(1)
# 4-element Vector{Vector{Int64}}:
#  [0, 0, 0] => 1
#  [1, 0, 0] => x¹
#  [0, 1, 0] => y¹
#  [0, 0, 1] => z¹
function poly_base_3D(poly_degree::Integer)
    base = Vector{Exponents}(undef, 0)
    for degree = 0 : poly_degree
        for ez = 0 : degree
            for ey = 0 : (degree-ez)
                ex = degree - ez - ey
                push!(base, [ex; ey; ez] )
            end
        end
    end
    return base
end

## Generic differential operators ∂ applied to a monomial
# These functions return a monomial or a vector of monomials, because ∂(monomial)
# can be a single monomial or it can be composed (+) by multiple monomials
# Example with ∂=∇²: ∇²(x²y²) = 2y² + 2x²

# ∂/∂dim, first derivative along dimension dim, returns a monomial
function ∂_∂dim_monomial(dim, m::Monomial)
    ∂ = deepcopy(m)
    e = m.exponents[dim]
    if e ≥ 1
        ∂.coefficient    *= e
        ∂.exponents[dim] -= 1
    else
        ∂.coefficient = 0
        ∂.exponents  .= 0
    end
    return ∂
end

# ∂ᵏ/∂dimᵏ, k-th derivative along dimension dim, k ≥ 1, returns a monomial
function ∂k_∂dim_monomial(k, dim, m::Monomial)
    ∂ = deepcopy(m)
    for i = 1:k
        ∂ = ∂_∂dim_monomial(dim, ∂)
    end
    return ∂
end

# ∇² = ∑ ∂²/∂²dim, laplacian, returns a vector of monomials
function ∇²_monomial(m::Monomial)
    return [ ∂k_∂dim_monomial(2, dim, m) for dim = 1:3 ]
end

function ∇⁴_monomial(m::Monomial)
    ∇² = ∇²_monomial(m)
    ∇⁴ = vcat([ ∇²_monomial(monomial∇²) for monomial∇² in ∇² ]...)
    return ∇⁴
end

# Evaluate at x,y,z=0 the monomial/vector of monomials obtained
# by applying the differential operator ∂_monomial to the monomial with unit coefficient
# and exponents e
function eval_at_0_∂_exponents(∂_monomial, e::Exponents)
    m = Monomial(e)
    ∂ = ∂_monomial(m)
    return eval_at_0(∂)
end

function poly_base_and_∂(poly_degree)
    # Collecting differential operator functions with a given order in a vector
    operators_on_monomial = [
        m -> ∂_∂dim_monomial(1, m),    # 1, ∂\∂ξ₁
        m -> ∂_∂dim_monomial(2, m),    # 2, ∂\∂ξ₂
        m -> ∂_∂dim_monomial(3, m),    # 3, ∂\∂ξ₃
        m -> ∇²_monomial(m),           # 4, ∇²
        m -> ∇⁴_monomial(m)            # 4, ∇⁴
    ]
    poly_base   = poly_base_3D(poly_degree)
    ∂_poly_base = [ [ eval_at_0_∂_exponents(∂_monomial, exponents) for exponents ∈ poly_base ] for ∂_monomial ∈ operators_on_monomial ]
    return poly_base, ∂_poly_base
end
