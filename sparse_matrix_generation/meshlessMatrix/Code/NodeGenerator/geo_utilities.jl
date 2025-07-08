function dot3(A, B)
    return A[1]*B[1] + A[2]*B[2] + A[3]*B[3]
end

function norm3(v)
    return sqrt( dot3(v,v) )
end

function cross3!(cross_out, v1, v2)
    cross_out[1] = v1[2]*v2[3]-v1[3]*v2[2]
    cross_out[2] = v1[3]*v2[1]-v1[1]*v2[3]
    cross_out[3] = v1[1]*v2[2]-v1[2]*v2[1]
    return nothing
end

function cross_triangle!(v_temp, v) 
    for vertex = 1 : 3
        v_temp[vertex] .= v[vertex]
    end
    for dim = 1 : 3
        v_temp[2][dim] -= v[1][dim]
        v_temp[3][dim] -= v[1][dim]
    end
    cross3!(v_temp[1], v_temp[2], v_temp[3]) # prodotto vettoriale in v_temp[1]
    return nothing
end

function number_of_locations(locations::Matrix)
    return size(locations, 1)
end

function get_location(locations::Matrix, ix_location, dim)
    return locations[ix_location, dim]
end