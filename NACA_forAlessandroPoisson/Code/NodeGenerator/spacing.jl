const pif = Float32(pi)

# Constant spacing object (e.g. for first generation)
struct ConstantSpacing
    s::Float32
    function ConstantSpacing(s)
        s = Float32(s)
        return new(s)
    end
end
getMinimumSpacing(spacingObject::ConstantSpacing) = spacingObject.s
getMaximumSpacing(spacingObject::ConstantSpacing) = spacingObject.s
function getSpacing(x, y, spacingObject::ConstantSpacing, geometryParameters; cacheId=1)
    s = spacingObject.s
    return s
end
getUniformSpacing(area, numberOfNodes) = 1.074 * sqrt(area/numberOfNodes)

struct WallRefinedSpacing
    minimumSpacing::Float32
    maximumSpacing::Float32
    wallSpacing::Float32
    wallGradingFactor::Float32
    xMinimum::Float32
    edgeGradingFactor::Float32
    function WallRefinedSpacing(maximumSpacing; maximumToWallRatio = 3f0, wallGradingFactor = 3f0,
                                                wallToMinimumRatio = 2f0, xMinimum = 0.01f0, edgeGradingFactor = 10f0)
        wallSpacing = maximumSpacing / maximumToWallRatio
        minimumSpacing = wallSpacing / wallToMinimumRatio
        return new(minimumSpacing, maximumSpacing, wallSpacing, wallGradingFactor, xMinimum, edgeGradingFactor)
    end
end
getMinimumSpacing(spacingObject::WallRefinedSpacing) = spacingObject.minimumSpacing
getMaximumSpacing(spacingObject::WallRefinedSpacing) = spacingObject.maximumSpacing
function getSpacing(x, y, spacingObject::WallRefinedSpacing, geometryParameters::GeometryParameters; cacheId=1)
    distanceFromWall = getDistanceFromClosestWall(x, y, geometryParameters, cacheId = cacheId)
    adimensionalDistanceFromWall = distanceFromWall / geometryParameters.referenceLength
    d = spacingObject.wallGradingFactor * adimensionalDistanceFromWall
    f = d^2 / ( 1 + d^2 )
    sMin = spacingObject.minimumSpacing
    sMax = spacingObject.maximumSpacing
    sAvgWall = spacingObject.wallSpacing
    Δs = sAvgWall - sMin
    eLeading = spacingObject.edgeGradingFactor * ( x - spacingObject.xMinimum )
    eTrailing = 2 * spacingObject.edgeGradingFactor * ( x - 1 )
    wLeading = eLeading^2 + 1
    wTrailing = 2 * ( eTrailing^2 + 1 )
    sWall = sAvgWall - Δs / wLeading - Δs / wTrailing
    s = sWall + (sMax - sWall) * f
    return s
end

# Spacing object where spacing is interpolated on given nodes (e.g. "old" nodes)
struct InterpolatedSpacing
    nodeData::NodeData
    spacingOnAllNodes::Vector{Float32}
    minimumSpacing::Float32
    maximumSpacing::Float32
    numberOfInterpolationNeighbors::Int
    interpolationExponent::Int
    function InterpolatedSpacing(nodeData, spacingOnAllNodes; numberOfInterpolationNeighbors=3, interpolationExponent=2)
        minimumSpacing = minimum(spacingOnAllNodes)
        maximumSpacing = maximum(spacingOnAllNodes)
        return new(nodeData, spacingOnAllNodes, minimumSpacing, maximumSpacing, numberOfInterpolationNeighbors, interpolationExponent)
    end
end
getMinimumSpacing(spacingObject::InterpolatedSpacing) = spacingObject.minimumSpacing
getMaximumSpacing(spacingObject::InterpolatedSpacing) = spacingObject.maximumSpacing
function getSpacing(x, y, spacingObject::InterpolatedSpacing, geometryParameters; cacheId=1)
    spacePartition      = spacingObject.nodeData.spacePartition
    spacePartitionCache = spacePartition.cache[cacheId]
    x, y = getCoordinatesLimitedByBoundary(x, y, geometryParameters)

    radius = getCellSpaceInversionInitialRadius(spacePartition)
    numberOfNeighbors = spacingObject.numberOfInterpolationNeighbors
    updateNNearestNeighbors!(x, y, numberOfNeighbors, spacingObject.nodeData.xy, radius, spacePartition, spacePartitionCache)

    numerator = 0f0
    denominator = 0f0
    p = spacingObject.interpolationExponent
    for i = 1 : numberOfNeighbors
        thisNeighbor = spacePartitionCache.list_neighbors[i]
        thisDistance = spacePartitionCache.list_distances[i]
        thisSpacing  = spacingObject.spacingOnAllNodes[thisNeighbor]

        weight = (thisDistance == 0) ? 1f6 : 1/thisDistance^p
        numerator   += weight*thisSpacing
        denominator += weight
    end
    s = numerator / denominator

    return s
end

function getBlendedSpacingOutside(s, x, y, spacingObject, geometryParameters, cacheId)
    boundaryDistance, idBoundary = getDistanceAndIdFromBoundary(x, y, geometryParameters, cacheId)
    if boundaryDistance < 0
        layer = geometryParameters.referenceLength / 3
        f = abs(boundaryDistance / layer)
        if f > 1
            f = one(f)
        end
        outerSpacing = 2 * getMaximumSpacing(spacingObject)
        s = (1-f) * s + f * outerSpacing
    end
    return s
end

function getBSpacing(x, y, spacingObject, geometryParameters; cacheId=1)
    s = getSpacing(x, y, spacingObject, geometryParameters, cacheId=cacheId)
    return getBlendedSpacingOutside(s, x, y, spacingObject, geometryParameters, cacheId)
end

#=
adim(dist, λ) = (1-dist^2) / (1+(λ*dist)^2) # λ→0 => retta [0,1]→[1,0], λ=5 => spancia in basso
=#