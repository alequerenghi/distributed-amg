function Hermite_coefficients(N)
    a = [ zeros(Int, n+3) for n=0:N ]
    a[1][1] = 1 # n=0
    if N > 0
        a[2][2] = 1 # n=1
        for n = 2 : N
            a[n+1][1] = -(n-1)*a[n-1][1]
            for k = 1 : n
                a[n+1][k+1] = a[n][k] - (n-1)*a[n-1][k+1]
            end
        end
    end
    return a[end][1:end-2]
end

function Horner_scheme(a, x)
    y = zero(x)
    N = length(a)
    for k = N : -1 : 1
        y = a[k] + y*x
    end
    return y
end

function starting_roots(a, x)
    roots = x[[]]
    y_old = Horner_scheme(a, x[1])
    sign_root(y) = sign(y)>0 ? true : false
    for xi ∈ x
        y_new = Horner_scheme(a, xi)
        if sign_root(y_new) ≠ sign_root(y_old)
            push!(roots, xi)
        end
        y_old = y_new
    end
    return roots
end

function poly_roots!(a, x)
    da = ( ( eachindex(a) .- 1 ) .* a )[2:end]
    for i ∈ eachindex(x)
        dx = one(x[1])
        while abs(dx/x[i]) > 1e-10
            y  = Horner_scheme( a, x[i])
            dy = Horner_scheme(da, x[i])
            dx = y/dy
            x[i] -= dx
        end
    end
    return nothing
end

function Hermite_roots(N)
    a = Hermite_coefficients(N)
    v = range(-5, 5, length=100)
    x = starting_roots(a, v)
    poly_roots!(a, x)
    return x
end
