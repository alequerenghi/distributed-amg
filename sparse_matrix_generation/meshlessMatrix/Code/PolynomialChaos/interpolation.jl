using LinearAlgebra

function polynomial_chaos_coefficients(q)
    M = length(q)
    c = zeros((q.+1)...)
    linear2cartesian = CartesianIndices(c)
    cartesian2linear = LinearIndices(c)
    r = [ Hermite_roots(qᵢ+1) for qᵢ ∈ q ]
    a = [ Hermite_coefficients(qᵢ) for qᵢ = 0:maximum(q) ]
    ξ = zeros(M)
    base = prod(q.+1)
    A = zeros(base, base)
    for i ∈ eachindex(c)
        cartesian_i = linear2cartesian[i]
        for ki ∈ eachindex(ξ)
            ci = cartesian_i[ki]
            ξ[ki] = r[ki][ci]
        end
        for j ∈ eachindex(c)
            cartesian_j = linear2cartesian[j]
            Aij = 1.0
            for kj ∈ eachindex(ξ)
                cj = cartesian_j[kj]
                Aij *= Horner_scheme(a[cj], ξ[kj]) # evaluation of Hermite polynomial of coefficients a[cj] at ξ[kj]
            end
            A[i,j] = Aij
        end
    end
    iA = inv(A)
    #vc = [ reshape(iA[i,:], (q.+1)...) for i ∈ eachindex(c) ]
    #return reshape(vc, (q.+1)...)
    return iA, (l2c=linear2cartesian, c2l=cartesian2linear)
end

function μσ_from_full_matrix(φ, indices)
    μ    =  φ[1,:] # φ₀₀…₀
    σ²   = -0*μ
    base = length( indices.l2c )    # number of elements in the base = (q₁+1)·(q₂+1)···
    M    = length( indices.l2c[1] ) # number of stochastic variables 1,2,...
    I    = [ indices.l2c[k][j] for k=1:base, j=1:M ] # matrix where each row holds the cartesian indices of element of base
    size_φ = size(φ, 2)
    for j = 1 : size_φ
        for k = 2 : base # salto k=1 ossia φ₀₀…₀ perchè σ² = -φ²₀₀…₀ + ∑φ²ᵢ₁…ᵢₘi₁!⋯iₘ! e salto il primo termine della somma che si cancella con -φ²₀₀…₀
            λ = φ[k,j]^2
            for iM = 1 : M
                λ *= factorial( I[k,iM]-1 )
            end
            σ²[j] += λ
        end
    end
    return (μ=μ, σ=sqrt.(σ²))
end
