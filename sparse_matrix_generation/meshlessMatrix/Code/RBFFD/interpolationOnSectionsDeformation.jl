struct CartesianPlaneYZtmp
    distance::Vector{Float32}
    field   ::Vector{Float64}
    cellDist::Vector{Float32}
    cellIx  ::Vector{Int64}
    function CartesianPlaneYZtmp()
        distance = zeros(Float32, 4)
        field    = zeros(Float64, 4)
        cellDist = zeros(Float32, 4)
        cellIx   = zeros(Float64, 4)
        return new(distance, field, cellDist, cellIx)
    end
end
 
struct CartesianPlaneYZ
    x       ::Vector{Float32}
    yz      ::AbstractVector{Float32}
    distance::Matrix{Float32}
    spacing ::Matrix{Float32}
    field   ::Matrix{Float64}
    tmp     ::CartesianPlaneYZtmp
    function CartesianPlaneYZ(x, Nyz)
        yzFull = range(0, 1, length=Nyz)
        yz     = yzFull[1:end-1]
        Nyz   -= 1
        distance = zeros(Float32, Nyz, Nyz)
        spacing  = zeros(Float32, Nyz, Nyz)
        field    = zeros(Float64, Nyz, Nyz)
        x        = Float32[x]
        tmp      = CartesianPlaneYZtmp()
        return new(x, yz, distance, spacing, field, tmp)
    end
end

import Base.length
length(c::CartesianPlaneYZ) = length(c.yz)^2
function getSpaceIndexes(c::CartesianPlaneYZ, linearIndex)
    linearIndex -= 1
    n = length(c.yz)
    i = linearIndex % n
    j = linearIndex ÷ n
    return i+1, j+1
end
function getCoordinate(c::CartesianPlaneYZ, linearIndex, dim)
    if dim==1
        return c.x[1]
    else
        i, j = getSpaceIndexes(c, linearIndex)
        k = (dim==2) ? i : j
        return c.yz[k]
    end
end

function periodicIndex(i, iMax)
    if i > iMax
        i -= iMax
    elseif i < 1
        i += iMax
    end
    return i
end

function getDistanceAndField(i, j, δi, δj, iMax, c, numberOfInnerPoints, sumField)
    iNew = periodicIndex(i+δi, iMax)
    jNew = periodicIndex(j+δj, iMax)
    distance = c.distance[iNew, jNew]
    field    = c.field[iNew, jNew]
    if distance ≥ 0
        numberOfInnerPoints += 1
        sumField += field
    end
    return distance, field, numberOfInnerPoints, sumField
end

function updateTmpFourPoints!(c::CartesianPlaneYZ, i, j, iMax)
    δi = (0, 1, 1, 0)
    δj = (0, 0, 1, 1)
    numberOfInnerPoints = 0
    sumField            = 0.0
    for k = 1:4
        distance, field, numberOfInnerPoints, sumField = getDistanceAndField(i, j, δi[k], δj[k], iMax, c, numberOfInnerPoints, sumField)
        c.tmp.distance[k] = distance
        c.tmp.field[k]    = field
    end
    return numberOfInnerPoints, sumField
end

function getExtendedPoints!(c::CartesianPlaneYZ, i, j, iMax)
    numberOfInnerPoints = 0
    sumField            = 0.0
    for δi = (-1, 2)
        for δj = (0, 1)
            distance, field, numberOfInnerPoints, sumField = getDistanceAndField(i, j, δi, δj, iMax, c, numberOfInnerPoints, sumField)
            distance, field, numberOfInnerPoints, sumField = getDistanceAndField(i, j, δi, δj, iMax, c, numberOfInnerPoints, sumField)
        end
    end
    return numberOfInnerPoints, sumField
end

function updateLocalIntersections!(c::CartesianPlaneYZ)
    d        = c.tmp.distance
    cellDist = c.tmp.cellDist
    cellIx   = c.tmp.cellIx
    indexOfIntersections = 0
    for ix = 1:4
        dA = d[ix]
        ixNext = periodicIndex(ix + 1, 4)
        dB = d[ixNext]
        innerA = dA≥0 && dB<0
        innerB = dB≥0 && dA<0
        if innerA || innerB
            indexOfIntersections += 1
            cellDist[indexOfIntersections] = innerA ? dA/(dA-dB) : dB/(dB-dA)
            cellIx[indexOfIntersections]   = innerA ? ix : ixNext
        end
    end
    return indexOfIntersections
end

function getLocalIntersections(c::CartesianPlaneYZ; shift=0)
    d1  = c.tmp.cellDist[1+shift]
    d2  = c.tmp.cellDist[2+shift]
    ix1 = c.tmp.cellIx[1+shift]
    ix2 = c.tmp.cellIx[2+shift]
    return d1, d2, ix1, ix2
end

function getIx3(ix1, ix2, c::CartesianPlaneYZ)
    d = c.tmp.distance
    ix3 = 1
    for ix = 1:4
        if (ix != ix1) && (ix != ix2)
            if d[ix] ≥ 0
                ix3 = ix
            end
        end
    end
    return ix3
end

function get_dI_and_dA(i, j, iMax, c::CartesianPlaneYZ)
    dI = 0.0
    dA = 0.0
    numberOfFourInnerPoints, sumFourField = updateTmpFourPoints!(c, i, j, iMax)
    if numberOfFourInnerPoints == 4
        numberOfExtendedInnerPoints, sumExtendedField = getExtendedPoints!(c, i, j, iMax)
        if numberOfExtendedInnerPoints == 8
            dI = (7/24) * sumFourField - (1/48) * sumExtendedField
        else
            dI = sumFourField / 4
        end
        dA = 1.0
    elseif numberOfFourInnerPoints > 0
        numberOfIntersections = updateLocalIntersections!(c)
        d1, d2, ix1, ix2 = getLocalIntersections(c)
        f = c.tmp.field
        f1 = f[ix1] 
        f2 = f[ix2]
        if numberOfIntersections ≤ 2
            if numberOfFourInnerPoints == 1
                dI = f1 * d1*d2 / 6
                dA = d1*d2 / 2
            elseif numberOfFourInnerPoints == 2
                fh = (f1+f2)/2
                dI = (f1+fh)*d1 + (f2+fh)*d2 + fh*(d1+d2)
                dI /= 12
                dA = (d1+d2)/2
            elseif numberOfFourInnerPoints == 3
                ix3 = getIx3(ix1, ix2, c)
                f3 = f[ix3]
                dI = (f1+f3)*d1 + (f2+f3)*d2 + f3*(1-d1*d2)
                dI /= 6
                dA = 1 - (1-d1)*(1-d2)/2
            end
        else
            d3, d4, ix3, ix4 = getLocalIntersections(c, shift=2)
            f3 = f[ix3]
            f4 = f[ix4]
            if ix1 == 1 # 1 3 3 1
                dI = (f1 * d1*d4 + f3 * d2*d3) / 6
                dA = (d1*d4 + d2*d3) / 2
            else # 2 2 4 4
                dI = (f2 * d1*d2 + f4 * d3*d4) / 6
                dA = (d1*d2 + d3*d4) / 2
            end
        end
    end
    return dI, dA
end

function getFieldIntegral(c::CartesianPlaneYZ)
    n = length(c.yz)
    I = 0.0
    A = 0.0
    for i = 1:n
        for j = 1:n
            dI, dA = get_dI_and_dA(i, j, n, c)
            I += dI
            A += dA
        end
    end
    return I/n^2, A/n^2
end

function updateEnoughNeighborsForInsideOutsideValutation!(node_data::NodeData, sp::SpacePartition, SP_temp::SpacePartition_tData, minRadius, maxRadius)
    radius = minRadius
    nFound = 0
    nMax   = 19
    nBoundaryNodes = 0
    foundNearestNode = false
    nearestSpacing = 0f0
    while (nBoundaryNodes == 0) && (nFound < nMax) && (radius <= maxRadius)
        nFound, nBoundaryNodes = NNS_ordered!(node_data, radius, sp, SP_temp)
        if nFound == 0
            radius *= 2
        else
            if !foundNearestNode
                foundNearestNode = true
                nearestNode    = SP_temp.list_neighbors[1]
                nearestSpacing = node_data.spacing[nearestNode]
                maxRadius      = 2.0f0 * nearestSpacing
            end
            radius *= Float32( cbrt( nMax / nFound ) )
        end
    end
    foundBoundaryNodes = nBoundaryNodes > 0
    return foundBoundaryNodes, foundNearestNode, nearestSpacing
end

function getNearestBoundaryNodeGlobalIx(SP_temp::SpacePartition_tData)
    ix = 1
    while !SP_temp.listIsBoundary[ix]
        ix += 1
    end
    return SP_temp.list_neighbors[ix]
end

function getBoundaryDistance(node_data::NodeData, nodeCoordinates::Vector{Float32}, boundaryNodeGlobalIx)
    boundaryIx = node_data.global2boundary_ix[boundaryNodeGlobalIx]
    distance = 0f0
    for dim = 1:3
        Δx = nodeCoordinates[dim] - node_data.xyz[boundaryNodeGlobalIx, dim]
        if Δx > 0.5
            Δx -= 1
        elseif Δx < -0.5
            Δx += 1
        end
        distance += Δx * node_data.boundary_normals[boundaryIx, dim]
    end
    return -distance
end

function updateInside!(cartesianPlaneYZ::CartesianPlaneYZ, node_data::NodeData, sp::SpacePartition, spacingParameters::SpacingParameters)
    N_threads = nthreads()
    N_centers = length(cartesianPlaneYZ)
    minRadius = spacingParameters.s_min_max[1]
    maxRadius = spacingParameters.s_min_max[2]
    @threads for thread_id = 1 : N_threads
        SP_temp                = SpacePartition_tData()
        chunk_ix_1, chunk_ix_2 = vector_chunk_ix(N_centers, N_threads, thread_id)
        for RBF_FD_node = chunk_ix_1 : chunk_ix_2
            for dim = 1 : 3
                SP_temp.coords_node[dim] = getCoordinate(cartesianPlaneYZ, RBF_FD_node, dim)
            end
            foundBoundaryNodes, foundNearestNode, nearestSpacing = updateEnoughNeighborsForInsideOutsideValutation!(node_data, sp, SP_temp, minRadius, maxRadius)
            if foundBoundaryNodes
                nearestBoundaryNodeGlobalId = getNearestBoundaryNodeGlobalIx(SP_temp)
                distance = getBoundaryDistance(node_data, SP_temp.coords_node, nearestBoundaryNodeGlobalId)
                isInside = distance >= 0
            else
                isInside = foundNearestNode
                distance = isInside ? 1f0 : -1f0
            end
            iPlane, jPlane = getSpaceIndexes(cartesianPlaneYZ, RBF_FD_node)
            cartesianPlaneYZ.distance[iPlane, jPlane] = distance
            if foundNearestNode
                cartesianPlaneYZ.spacing[iPlane, jPlane] = nearestSpacing
            end
        end
    end
    return nothing
end

function getInletArea(nodeData::NodeData, spacePartition::SpacePartition, spacingParameters::SpacingParameters; Nyz = 200)
    cartesianPlaneYZ = CartesianPlaneYZ(0, Nyz)
    updateInside!(cartesianPlaneYZ, nodeData, spacePartition, spacingParameters)
    integral, area = getFieldIntegral(cartesianPlaneYZ)
    return area
end

function getVolume(nodeData::NodeData, spacePartition::SpacePartition, spacingParameters::SpacingParameters;
                   Nx=101, Nyz=150)
    cartesianPlaneYZ = CartesianPlaneYZ(0, Nyz)
    xSections = range(0, 1, length=Nx)[1:end-1]
    dxSections = xSections[2] - xSections[1]
    volume = 0.0
    for x in xSections
        cartesianPlaneYZ.x[1] = x
        updateInside!(cartesianPlaneYZ, nodeData, spacePartition, spacingParameters)
        I, A = getFieldIntegral(cartesianPlaneYZ)
        volume += A * dxSections
    end
    return volume
end

function getVolumeOverSurfaceRatio(∂, reduction::ReducedPoisson)
    ∇²boundary = ∂[4].A_known
    numberOfInternalNodes = size(∇²boundary, 1)
    numberOfBoundaryNodes = size(∇²boundary, 2)
    v1 =              ones(numberOfInternalNodes)
    v2 = ∇²boundary * ones(numberOfBoundaryNodes)
    return -getCompatibilityCoefficient(v1, v2, reduction)
end