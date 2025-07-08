struct SpacingParameters
    s_min_max::Vector{Float32}
           λ::Float32
    function SpacingParameters(; s_min, s_max, λ)
        s_min_max = Float32.( [s_min, s_max] )
        λ         = Float32(λ)
        new(s_min_max, λ)
    end
end

adim(dist, λ) = (1-dist^2) / (1+(λ*dist)^2) # λ→0 => retta [0,1]→[1,0], λ=5 => spancia in basso
function spacing_function(x, y, z, spacing_parameters, geometry_parameters, distance)
    s_min = spacing_parameters.s_min_max[1]
    s_max = spacing_parameters.s_min_max[2]
    λ     = spacing_parameters.λ
    if distance < -s_min # outside
        s_max *= 3
    end

    c = adim(abs(distance), λ)
    s = c*s_min + (1-c)*s_max
    if s<s_min ; s = s_min ; end
    if s>s_max ; s = s_max ; end
    return s
end
