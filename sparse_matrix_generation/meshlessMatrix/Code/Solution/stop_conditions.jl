#= TODO

mutable struct stop_variables
    timestep

end

function stop(stop_variables)
    compute = true
    if (timestep > 55) || (counter > 51)
        compute[1] = false
    end
    return compute
end
=#
