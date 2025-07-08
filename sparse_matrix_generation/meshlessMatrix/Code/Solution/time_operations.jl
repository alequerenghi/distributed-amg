function extrapolation!(f_new, f_old, γ)
    # γ=0 => no extrapolation f_(n+1) = f_(n), γ=1 => linear extrapolation f_(n+1) = 2f_(n)-f_(n-1)
    w_old = 1 + γ
    w_new =   - γ
    for i ∈ eachindex(f_new)
        f_new[i] = w_old * f_old[i] + w_new * f_new[i]   # f_(n+1) = w_old*f_(n) + w_new*f_(n-1)
    end
    return nothing
end

function square_dt(Gear_f, Δt, node_data)
    v = zero(  Gear_f[1][1] / Δt )
    w = zero( node_data.spacing[1] )
    for i ∈ eachindex(Gear_f[1])
        node = node_data.internal2global_ix[i]
        gi = ( Gear_f[2][i] - Gear_f[1][i] ) / Δt
        wi = node_data.spacing[node]^3
        v += wi * gi^2
        w += wi
    end
    return v, w
end

function getDuDt(uvw, Δt, node_data)
    RMS_uvw, w_uvw = square_dt(uvw[1], Δt, node_data)
    for dim = 2 : 3
        RMS_dim, w_dim = square_dt(uvw[dim], Δt, node_data)
        RMS_uvw += RMS_dim
        w_uvw   += w_dim
    end
    RMS_uvw = sqrt(RMS_uvw/w_uvw)
    return RMS_uvw
end

function getMaxAbs(v::AbstractVector)
    maxAbsV = abs(v[1])
    for vi in v
        absVi = abs(vi)
        if absVi > maxAbsV
            maxAbsV = absVi
        end
    end
    return maxAbsV
end

function getMaxAbsU(uvw, new)
    maxAbsU = getMaxAbs(uvw[1][new])
    for dim = 2:3
        maxAbsUdim = getMaxAbs(uvw[dim][new])
        if maxAbsUdim > maxAbsU
            maxAbsU = maxAbsUdim
        end
    end
    return maxAbsU
end
getMaxAbsUP(uvw, new, p) = getMaxAbsU(uvw, new), getMaxAbs(p)

function getApproximateReferenceVelocityWeights(nodeData::NodeData)
    dVolumeInternal = nodeData.spacing[.!nodeData.is_boundary] .^ 3
    dVolumeBoundary = nodeData.spacing[  nodeData.is_boundary] .^ 3
    volume = sum( dVolumeInternal ) + sum( dVolumeBoundary )/2
    weights = dVolumeInternal / volume
    return weights
end

mutable struct TwoValues
    old::Float64
    new::Float64
    counter::Int
    function TwoValues()
        return new(0.0, 0.0, 0)
    end
end

function updateAndGetRelativeDifference!(v::TwoValues, new::Float64, thresholdDifference)
    v.old = v.new
    v.new = new
    relativeDifference = abs(v.new - v.old) / v.new
    if relativeDifference < thresholdDifference
        v.counter += 1
    else
        v.counter = 0
    end
    return relativeDifference
end