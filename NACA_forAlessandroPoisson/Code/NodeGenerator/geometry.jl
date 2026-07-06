const Point = Vector{Float32}
getPoint() = Point(undef, 2)
function getPoint(x, y)
    p = getPoint()
    p[1] = x
    p[2] = y
    return p
end
function getRotated90!(p::Point)
    r = getPoint()
    r[1] =  p[2]
    r[2] = -p[1]
    return r
end

struct ProjectionCache
    projectedPoint::Point
    normal::Point
    isOut::Vector{Bool}
    function ProjectionCache()
        projectedPoint = getPoint()
        normal = getPoint()
        isOut = [ false ]
        return new(projectedPoint, normal, isOut)
    end
end
const ProjectionCacheThreads = Vector{ProjectionCache}
function getProjectionCacheThreads()
    numberOfCaches  = (@isdefined nthreads) ? nthreads() : 1
    projectionCacheThreads = [ ProjectionCache() for cacheId = 1:numberOfCaches ]
    return projectionCacheThreads
end

struct Edge
    pointA::Point
    pointB::Point
    parallel::Point
    edgeLength::Float32
    projectionCacheThreads::ProjectionCacheThreads
    function Edge(xA, yA, xB, yB)
        pointA = getPoint(xA, yA)
        pointB = getPoint(xB, yB)
        parallel = pointB - pointA
        edgeLength = norm(parallel)
        parallel = parallel / edgeLength
        normal = getRotated90!(parallel)
        projectionCacheThreads = getProjectionCacheThreads()
        for cache = projectionCacheThreads
            cache.normal .= normal
        end
        return new(pointA, pointB, parallel, edgeLength, projectionCacheThreads)
    end
end
getCache(edge::Edge, cacheId) = edge.projectionCacheThreads[cacheId]

function updateProjectedPoint!(cache::ProjectionCache, edge::Edge, x, y)
    projectedPoint = cache.projectedPoint
    normal = cache.normal
    pA = edge.pointA
    pB = edge.pointB
    parallel = edge.parallel
    Δx = x - pA[1]
    Δy = y - pA[2]
    parallelCoordinate = Δx * parallel[1] + Δy * parallel[2]
    orthogonalCoordinate = Δx * normal[1] + Δy * normal[2]
    if parallelCoordinate < 0
        projectedPoint .= pA
    elseif parallelCoordinate > edge.edgeLength
        projectedPoint .= pB
    else
        projectedPoint  .= parallel
        projectedPoint .*= parallelCoordinate
        projectedPoint .+= pA
    end
    cache.isOut[1] = ( orthogonalCoordinate > 0 )
    return nothing
end

function getNACA00coefficientsAndLeadingEdgeCylinderCenter(NACA00xx::Int)
    t = NACA00xx / 100
    coefficients = 5*t * [0.2969, -0.1281, -0.3516, 0.2843, -0.1015]
    xLeadingEdgeCylinderCenter = 1.1019 * t^2
    return coefficients, xLeadingEdgeCylinderCenter
end
struct NACA
    coefficients::Vector{Float32}
    xLeadingEdgeCylinderCenter::Float32
    projectionCacheThreads::ProjectionCacheThreads
    function NACA(NACA00xx)
        coefficients, xLeadingEdgeCylinderCenter = getNACA00coefficientsAndLeadingEdgeCylinderCenter(NACA00xx)
        projectionCacheThreads = getProjectionCacheThreads()
        return new(coefficients, xLeadingEdgeCylinderCenter, projectionCacheThreads)
    end
end
getCache(naca::NACA, cacheId) = naca.projectionCacheThreads[cacheId]

struct GeometryParameters
    xMin::Float32
    xMax::Float32
    yMin::Float32
    yMax::Float32
    referenceLength::Float32
    polygonalBoundary::Vector{Edge}
    curvedBoundary::NACA
end
function GeometryParameters(NACA00xx; upstreamChords = 2, downstreamChords = 4, heightChords = 1)
    xMin = -upstreamChords
    xMax = downstreamChords + 1
    yMin = 0
    yMax = heightChords
    referenceLength = 1

    inlet       = Edge(xMin, yMax, xMin, yMin)
    outlet      = Edge(xMax, yMin, xMax, yMax)
    bottomLeft  = Edge(xMin, yMin, 0f0,  yMin)
    bottomRight = Edge(1f0,  yMin, xMax, yMin)
    top         = Edge(xMax, yMax, xMin, yMax)
    polygonalBoundary = [inlet, outlet, bottomLeft, bottomRight, top]
    curvedBoundary = NACA(12)
    
    return GeometryParameters(xMin, xMax, yMin, yMax, referenceLength, polygonalBoundary, curvedBoundary)
end
function getArea(geometryParameters::GeometryParameters)
    Δx = geometryParameters.xMax - geometryParameters.xMin
    Δy = geometryParameters.yMax - geometryParameters.yMin
    return Δx * Δy
end

function getLimitedValues(x::T, xMin::T, xMax::T) where T
    if x < xMin
        x = xMin
    elseif x > xMax
        x = xMax
    end
    return x
end

function getNACAprofileAndDerivatives(x, naca::NACA)
    if 0 ≤ x ≤ 1
        c = naca.coefficients
        sqrtx = sqrt(x)
        y = c[1] * sqrtx +
            c[2] * x +
            c[3] * x^2 +
            c[4] * x^3 +
            c[5] * x^4
        dy = c[1] / (2*sqrtx) +
             c[2] +
             c[3] * 2*x +
             c[4] * 3*x^2 +
             c[5] * 4*x^3
        ddy = -c[1] / (4*x*sqrtx) +
               c[3] * 2 +
               c[4] * 6*x +
               c[5] * 12*x^2
    else
        y = dy = ddy = 0f0
    end
    return y, dy, ddy
end

function isInWall(x, y, naca::NACA)
    isIn = true
    if 0 ≤ x ≤ 1
        yWall, dyWall, ddyWall = getNACAprofileAndDerivatives(x, naca)
        isIn = y >= yWall
    end
    return isIn
end

function getWallNormal(x, dy)
    if x < 1f-5
        return 1f0, 0f0
    end
    gx = dy
    gy = -1f0
    normG = sqrt( gx^2 + gy^2 )
    return gx/normG, gy/normG
end

function getProjectedXOnLeadingEdgeCylinderCenter(x, y, naca::NACA)
    xCenter = naca.xLeadingEdgeCylinderCenter
    rCylinder = xCenter
    Δx = x - xCenter
    distanceFromCenter = sqrt( Δx^2 + y^2 )
    xProj = xCenter + rCylinder * Δx / distanceFromCenter
    return xProj
end

function getGoodStartingPointForProjection(x, y, naca::NACA)
    xProj = x
    if x < naca.xLeadingEdgeCylinderCenter
        xProj = getProjectedXOnLeadingEdgeCylinderCenter(x, y, naca)
    elseif x > 1
        xProj = one(x)
    end
    return xProj
end

function getIterativeProjection(xPoint, yPoint, x, naca::NACA; absoluteTolerance = 1f-4) # CONSIDERARE TOLLERANZA RELATIVA
    continueIteration = true
    iterationCount = 0
    while continueIteration
        iterationCount += 1
        y, dy, ddy = getNACAprofileAndDerivatives(x, naca)
        Δy = y - yPoint
        h = x + Δy * dy
        dh = 1 + dy^2 + Δy * ddy
        xOld = x
        x += (xPoint - h) / dh
        x = getLimitedValues(x, 0f0, 1f0)
        Δx = abs(x - xOld)
        approximateΔy = abs(Δx * dy)
        Δ = max(Δx, approximateΔy)
        continueIteration = ( Δ > absoluteTolerance ) & ( iterationCount < 50 )
    end
    y, dy, ddy = getNACAprofileAndDerivatives(x, naca)
    return x, y, dy
end

function updateProjectedPoint!(cache::ProjectionCache, naca::NACA, x, y)
    projectedPoint = cache.projectedPoint
    normal = cache.normal
    isOut = cache.isOut
    if y < 0
        y = 0f0
    end
    if y < 1f-6
        if x ≤ naca.xLeadingEdgeCylinderCenter
            projectedPoint .= 0
            normal[1] = 1
            normal[2] = 0
            isOut[1] = ( x > 0 )
            return nothing
        elseif x ≥ 1
            projectedPoint[1] = 1
            projectedPoint[2] = 0
            _, dy, ddy = getNACAprofileAndDerivatives(projectedPoint[1], naca)
            normal[1], normal[2] = getWallNormal(projectedPoint[1], dy)
            isOut[1] = ( x < 1 )
            return nothing
        end
    end
    isOut[1] = !isInWall(x, y, naca)
    xProj = getGoodStartingPointForProjection(x, y, naca)
    if xProj > 0
        projectedPoint[1], projectedPoint[2], dy = getIterativeProjection(x, y, xProj, naca)
        normal[1], normal[2] = getWallNormal(projectedPoint[1], dy)
    else
        projectedPoint .= 0
        normal[1] = 1
        normal[2] = 0
    end
    return nothing
end
function getDistance!(cache::ProjectionCache, object, x, y)
    updateProjectedPoint!(cache, object, x, y)
    projectedPoint = cache.projectedPoint
    Δx = x - projectedPoint[1]
    Δy = y - projectedPoint[2]
    distance = sqrt( Δx^2 + Δy^2 )
    if cache.isOut[1]
        distance = -distance
    end
    return distance
end

function getDistanceFromClosestWall(x, y, geometryParameters::GeometryParameters; cacheId = 1)
    naca = geometryParameters.curvedBoundary
    cache = getCache(naca, cacheId)
    distance = getDistance!(cache, naca, x, y)
    return distance
end
    
function getUpdatedMinimumDistanceAndId(minimumDistance, minimumId, newDistance, newId)
    if abs(newDistance) < abs(minimumDistance) + 1f-5
        minimumDistance = newDistance
        minimumId = newId
    end
    return minimumDistance, minimumId
end

function getDistanceAndIdFromBoundary(x, y, geometryParameters::GeometryParameters, cacheId)
    xMin = geometryParameters.xMin
    xMax = geometryParameters.xMax
    yMin = geometryParameters.yMin
    yMax = geometryParameters.yMax

    d = 1f10
    id = 0
    edges = geometryParameters.polygonalBoundary
    for thisId = eachindex(edges)
        edge = edges[thisId]
        cache = getCache(edge, cacheId)
        thisDistance = getDistance!(cache, edge, x, y)
        d, id = getUpdatedMinimumDistanceAndId(d, id, thisDistance, thisId)
    end
    naca = geometryParameters.curvedBoundary
    cache = getCache(naca, cacheId)
    thisDistance = getDistance!(cache, naca, x, y)
    thisId = 6
    d, id = getUpdatedMinimumDistanceAndId(d, id, thisDistance, thisId)

    return d, id
end

function isInside(x, y, geometryParameters::GeometryParameters) # AGGIORNARE NEL CASO DI DOMINIO NON RETTANGOLARE
    inX = geometryParameters.xMin ≤ x ≤ geometryParameters.xMax
    inY = geometryParameters.yMin ≤ y ≤ geometryParameters.yMax
    inWall = isInWall(x, y, geometryParameters.curvedBoundary)
    return inX & inY & inWall
end

function updateDistanceToClosestWall!(nodeData::NodeData, geometryParameters::GeometryParameters)
    d = nodeData.distanceToClosestWall
    for internalNode = eachindex(d)
        globalNode = nodeData.internal2global_ix[internalNode]
        x = nodeData.xy[globalNode, 1]
        y = nodeData.xy[globalNode, 2]
        d[internalNode] = getDistanceFromClosestWall(x, y, geometryParameters)
    end
    return nothing
end

# 1 top, 2 bottom, 3 left, 4 right
function updateNodeProperties!(globalIx, xyMatrix, boundaryNodeId, boundaryNormals, layerDistance, geometryParameters, cacheId)
    xMin = geometryParameters.xMin
    xMax = geometryParameters.xMax
    yMin = geometryParameters.yMin
    yMax = geometryParameters.yMax
    x = xyMatrix[globalIx, 1]
    y = xyMatrix[globalIx, 2]
    distanceBoundary, idBoundary = getDistanceAndIdFromBoundary(x, y, geometryParameters, cacheId)
    projected = false
    if distanceBoundary < layerDistance
        projected = true
        boundaryNodeId[globalIx] = idBoundary
        if idBoundary < 6
            edge = geometryParameters.polygonalBoundary[idBoundary]
            cache = getCache(edge, cacheId)
        else
            naca = geometryParameters.curvedBoundary
            cache = getCache(naca, cacheId)
        end
        projectedPoint = cache.projectedPoint
        normal = cache.normal
        for dim = eachindex(projectedPoint)
            xyMatrix[globalIx, dim] = projectedPoint[dim]
            boundaryNormals[globalIx, dim] = normal[dim]
        end
    end
    return projected
end

struct WallIntegralData
    xy::Matrix{Float32}
    normals::Matrix{Float32}
    segmentLength::Vector{Float32}
    numberOfMidpointsPerSegment::Int
    integrationCoefficients::Vector{Float64}
    integrandFunction::Vector{Float64}
end

function getIntegrationCoefficients(numberOfMidpointsPerSegment)
    coefficients = Dict(0 => [1, 1] / 2,
                        1 => [1, 4, 1] / 6,
                        2 => [1, 3, 3, 1] / 8,
                        3 => [7, 32, 12, 32, 7] / 90)
    return coefficients[numberOfMidpointsPerSegment]
end

function getWallIntegralData(naca::NACA; numberOfSegments = 100, numberOfMidpointsPerSegment = 1)
    numberOfSegmentEndPoints = numberOfSegments + 1
    xEndPoints = range(0f0, 1f0, length = numberOfSegmentEndPoints) .^ 1.5f0
    numberOfCyclicalPointsPerSegment = numberOfMidpointsPerSegment + 1
    numberOfIntegrationPoints = numberOfSegments * numberOfCyclicalPointsPerSegment + 1
    xy = zeros(Float32, numberOfIntegrationPoints, 2)
    normals = copy(xy)
    segmentLength = zeros(Float32, numberOfSegments)
    cache = getCache(naca, 1)
    projectedPoint = cache.projectedPoint
    normal = cache.normal
    pointIndex = 0
    for segmentIndex = 1 : numberOfSegments
        endPointIndex = segmentIndex
        x1 = xEndPoints[endPointIndex]
        x2 = xEndPoints[endPointIndex+1]
        y1, dy, ddy = getNACAprofileAndDerivatives(x1, naca)
        y2, dy, ddy = getNACAprofileAndDerivatives(x2, naca)
        lastSegmentPointIndex = numberOfCyclicalPointsPerSegment
        if segmentIndex == numberOfSegments
            lastSegmentPointIndex += 1
        end
        for segmentPointIndex = 1 : lastSegmentPointIndex
            pointIndex += 1
            w2 = Float32( ( segmentPointIndex - 1 ) / numberOfCyclicalPointsPerSegment )
            w1 = 1 - w2
            x = w1 * x1 + w2 * x2
            y = w1 * y1 + w2 * y2
            updateProjectedPoint!(cache, naca, x, y)
            for dim = 1 : 2
                xy[pointIndex, dim] = projectedPoint[dim]
                normals[pointIndex, dim] = normal[dim]
            end
        end
    end

    # Lunghezze
    numberOfTotalPointsPerSegment = numberOfMidpointsPerSegment + 2
    pointIndex = 1
    for segmentIndex = 1 : numberOfSegments
        thisSegmentLength = 0f0
        for segmentPointIndex = 2 : numberOfTotalPointsPerSegment
            pointIndex += 1
            previousPointIndex = pointIndex - 1
            xA = xy[previousPointIndex, 1]
            yA = xy[previousPointIndex, 2]
            xB = xy[pointIndex, 1]
            yB = xy[pointIndex, 2]
            Δx = xB - xA
            Δy = yB - yA
            thisSegmentLength += sqrt(Δx^2 + Δy^2)
        end
        segmentLength[segmentIndex] = thisSegmentLength
    end
    coefficients = getIntegrationCoefficients(numberOfMidpointsPerSegment)
    integrandFunction = zeros(numberOfIntegrationPoints)
    return WallIntegralData(xy, normals, segmentLength, numberOfMidpointsPerSegment, coefficients, integrandFunction)
end

function getWallIntegral(wallIntegralData::WallIntegralData)
    numberOfTotalPointsPerSegment = wallIntegralData.numberOfMidpointsPerSegment + 2
    integrandFunction = wallIntegralData.integrandFunction
    integral = zero(eltype(integrandFunction))
    pointIndex = 0
    for segmentIndex = eachindex(wallIntegralData.segmentLength)
        thisSegmentLength = wallIntegralData.segmentLength[segmentIndex]
        for segmentPointIndex = 1 : numberOfTotalPointsPerSegment
            pointIndex += 1
            thisIntegrationCoefficient = wallIntegralData.integrationCoefficients[segmentPointIndex]
            thisIntegrandFunction = integrandFunction[pointIndex]
            integral += thisSegmentLength * thisIntegrationCoefficient * thisIntegrandFunction
        end
        pointIndex -= 1
    end
    return integral
end