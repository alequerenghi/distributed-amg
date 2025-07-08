mutable struct GeometryParameters
           TPMStype::Int
             volume::Float32
        surfaceArea::Float32
    referenceLength::Float32
          inletArea::Float32
           periodic::Vector{Bool}
end
function GeometryParameters(TPMStype::Integer; periodic::Vector=[true, true, true])
    if TPMStype==1     # Gyroid
        surfaceArea = 3.10
    elseif TPMStype==2 # Schwarz D 
        surfaceArea = 3.85
    elseif TPMStype==3 # Schwarz D simple
        surfaceArea = 3.85
    elseif TPMStype==4 # Fisher Koch
        surfaceArea = 5.44
    end
    volume = 0.5
    referenceLength = 0.5
    inletArea = 0.5
    gP = GeometryParameters(TPMStype, volume, surfaceArea, referenceLength, inletArea, periodic)
    updateReferenceLength!(gP)
    return gP
end
function updateReferenceLength!(gP::GeometryParameters)
    gP.referenceLength = 4 * gP.volume / gP.surfaceArea
    return nothing
end

function getLevelSetValues(x::Float32, y::Float32, z::Float32, geometry_parameters)
    TPMStype = geometry_parameters.TPMStype
    ω  = Float32(2π)
    sx = sin(ω*x) ; cx = cos(ω*x)
    sy = sin(ω*y) ; cy = cos(ω*y)
    sz = sin(ω*z) ; cz = cos(ω*z)
    if TPMStype==1 # Gyroid
        G  = sx*cy + sy*cz + sz*cx
        Gx = cx*cy - sz*sx
        Gy = cy*cz - sx*sy
        Gz = cz*cx - sy*sz
    elseif TPMStype==2 # schwarzD
        G =  sx*sy*sz + sx*cy*cz + cx*sy*cz + cx*cy*sz
        Gx = cx*sy*sz + cx*cy*cz - sx*sy*cz - sx*cy*sz
        Gy = sx*cy*sz - sx*sy*cz + cx*cy*cz - cx*sy*sz
        Gz = sx*sy*cz - sx*cy*sz - cx*sy*sz + cx*cy*cz
    elseif TPMStype==3 # schwarzD simple
        G  = sx*sy*sz - cx*cy*cz
        Gx = cx*sy*sz + sx*cy*cz
        Gy = sx*cy*sz + cx*sy*cz
        Gz = sx*sy*cz + cx*cy*sz
    elseif TPMStype==4 # Fisher Koch
        Ω  = Float32(4π)
        sox = sin(Ω*x) ; cox = cos(Ω*x)
        soy = sin(Ω*y) ; coy = cos(Ω*y)
        soz = sin(Ω*z) ; coz = cos(Ω*z)
        G  =    cox*sy*cz +   cx*coy*sz +   sx*cy*coz
        Gx = -2*sox*sy*cz -   sx*coy*sz +   cx*cy*coz
        Gy =    cox*cy*cz - 2*cx*soy*sz -   sx*sy*coz
        Gz =   -cox*sy*sz +   cx*coy*cz - 2*sx*cy*soz
    end
    Gx *= ω
    Gy *= ω
    Gz *= ω
    gradientNorm = sqrt( Gx^2 + Gy^2 + Gz^2 )
    dist =  G  / gradientNorm
    nx =   -Gx / gradientNorm
    ny =   -Gy / gradientNorm
    nz =   -Gz / gradientNorm
    return dist, nx, ny, nz
end
#getLevelSetValues(xyz::Vector, geometry_parameters) = getLevelSetValues(xyz[1], xyz[2], xyz[3], geometry_parameters)

function getDistance(x, y, z, geometry_parameters)
    distanceValue, normalX, normalY, normalZ = getLevelSetValues(x, y, z, geometry_parameters)
    if distanceValue > 0.2
        distanceValue = 0.2
    end
    return distanceValue
end

function getCoordinatesAfterGradientStep(x, y, z, geometry_parameters)
    distanceValue, normalX, normalY, normalZ = getLevelSetValues(x, y, z, geometry_parameters)
    x += distanceValue * normalX
    y += distanceValue * normalY
    z += distanceValue * normalZ
    return x, y, z
end

function set_boundary_normals_and_id!(ids, normals, node, condition, id; nx=0, ny=0, nz=0)
    if condition
        ids[node]       = id
        normals[node,1] = nx
        normals[node,2] = ny
        normals[node,3] = nz
    end
    return nothing
end

# DA RIVEDERE PER INTEGRALI CON TRIANGOLAZIONE
#=
function project_along_nT!(xyz::Vector{Float32}, nT::Vector{Float32}, geometry_parameters; N_projection_iterations=5)
    for projection_iteration = 1 : N_projection_iterations
        l, gx, gy, gz = getLevelSetValues(xyz, geometry_parameters)
        ∇g_dot_nT = gx*nT[1] + gy*nT[2] + gz*nT[3]
        λ = -l / ∇g_dot_nT
        for dim = 1 : 3
            xyz[dim] += λ*nT[dim]
        end
    end
    return nothing
end
function compute_gradient!(∇g, xyz::Vector{Float32}, geometry_parameters)
    l, ∇g[1], ∇g[2], ∇g[3] = getLevelSetValues(xyz, geometry_parameters)
    return nothing
end
=#