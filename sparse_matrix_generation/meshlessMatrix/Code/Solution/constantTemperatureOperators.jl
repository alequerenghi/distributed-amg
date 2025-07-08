function updateMatrix!(LHS, λ, α, u, ∂_∂x)
    LHS.nzval .+= (2*α*λ) * ∂_∂x.nzval
    @inbounds for j = 1 : LHS.n
        k_start = LHS.colptr[j]
        k_end   = LHS.colptr[j+1] - 1
        for k = k_start : k_end
            i = LHS.rowval[k]
            if i==j
                LHS.nzval[k] -= α*λ^2 + λ*u[i]
            end
        end
    end
    return nothing
end

function getλ(steadyLHS, θ, α, u, ∂_∂x)
    c =         dot(θ, steadyLHS*θ)
    b = (2*α) * dot(θ, ∂_∂x*θ) - dot(θ, u.*θ)
    a =   -α  * dot(θ, θ)
    λ1  = (-b - sqrt(b^2 - 4*a*c) ) / (2*a)
    λ2  = (-b + sqrt(b^2 - 4*a*c) ) / (2*a)
    return max(λ1, λ2)
end

function rowMultiply!(M, v, sparseMatrixForIndices)
    @inbounds for j = 1 : sparseMatrixForIndices.n
        k_start = sparseMatrixForIndices.colptr[j]
        k_end   = sparseMatrixForIndices.colptr[j+1] - 1
        for k = k_start : k_end
            i = sparseMatrixForIndices.rowval[k]
            M[k] *= v[i]
        end
    end
    return nothing
end

function rowMultiply!(M, v)
    @inbounds for k = 1 : length(M.nzval)
        i = M.rowval[k]
        M.nzval[k] *= v[i]
    end
    return nothing
end

function addToDiagonal!(M, scalarValue)
    @inbounds for j = 1 : M.n
        k_start = M.colptr[j]
        k_end   = M.colptr[j+1] - 1
        for k = k_start : k_end
            i = M.rowval[k]
            if i == j
                M.nzval[k] += scalarValue
            end
        end
    end
    return nothing
end

function addRowScaledOperator!(M, scaleVectorOnRows, operator)
    @inbounds for k = 1 : length(operator.nzval)
        i = operator.rowval[k]
        M.nzval[k] += scaleVectorOnRows[i] * operator.nzval[k]
    end
    return nothing
end

function getSteadyLHS(∂, uvw, laplacianCoefficient)
    ∇² = ∂[4].A_unknown
    LHS = sparse_container(∇²)
    LHS.nzval .*= -laplacianCoefficient
    advect_LHS!(LHS, uvw, ∂, 1)
    return LHS
end

function getUnsteadyLHS(∂, diagonalValue, fictitiousTransientCoefficient, uvw, nodeData)
    ∇⁴ = ∂[5].A_unknown
    LHS = sparse_container(∇⁴)
    LHS.nzval .*= fictitiousTransientCoefficient
    #LHS.nzval .= 0
    addToDiagonal!(LHS, diagonalValue)
    #rowWeights = hyperviscosity_weights(fictitiousTransientCoefficient, 2, nodeData) .* getVelocityModule(uvw)
    #addRowScaledOperator!(LHS, rowWeights, ∇⁴)
    #LHS.nzval .+= fictitiousTransientCoefficient * 
    return LHS
end

function setConstantLHS!(LHS, steadyLHS, unsteadyLHS)
    LHS.nzval  .=   steadyLHS.nzval
    LHS.nzval .+= unsteadyLHS.nzval
    return LHS
end

function getUvw(nodeData_file_uvw, results_file_uvw, nodeData, RBFFDparametersField)
    nodeData_uvw::NodeData, spacePartition_uvw::SpacePartition = load(nodeData_file_uvw, "nodeData", "spacePartition")
    uvw_uvw::Vector{GearField}, FF_boundary_data_uvw::FF_BoundaryData = load(results_file_uvw, "uvw", "FF_boundary_data")
    uvw = [ Gear_field(nodeData.N_internal_nodes) for dim = 1:3 ]
    xyzi = nodeData.xyz[.!nodeData.is_boundary,:]
    for dim=1:3
        uvw[dim][1] .= RBF_FD_interpolation(RBFFDparametersField, nodeData_uvw, FF_boundary_data_uvw.uvw[1], spacePartition_uvw, uvw_uvw[dim][1], xyzi)
        uvw[dim][2] .= uvw[dim][1]
    end
    return uvw
end

function getBoundaryField(RBFFDparametersField, nodeData, boundaryDataT, spacePartition, θ, nodeData_fine_file)
    nodeData_fine::NodeData = load(nodeData_fine_file, "nodeData")
    boundaryXYZ = nodeData_fine.xyz[nodeData_fine.is_boundary,:]
    boundaryNormals = nodeData_fine.boundary_normals
    boundary∂θ∂n = RBF_FD_interpolation∂_∂n(RBFFDparametersField, nodeData, boundaryDataT, spacePartition, θ, boundaryXYZ, boundaryNormals)
    return boundaryXYZ, boundary∂θ∂n
end

function getBoundaryDerivative(RBFFDparametersField, nodeData, boundaryData, spacePartition, T)
    boundaryXYZ = nodeData.xyz[nodeData.is_boundary,:]
    ∂ = RBF_FD_FixedNeighbors(RBFFDparametersField, nodeData, boundaryData, spacePartition, neighborIndices, boundary=true)
    boundary∂θ∂n = sum( dim -> (∂[dim].A_unknown * θ) .* nodeData.boundary_normals[:,dim], 1:3)
    return boundaryXYZ, boundary∂θ∂n
end

#=
function getSurfacePerSlice(xSections, boundaryXYZ, totalSurface)
    numberOfBoundaryNodes = size(boundaryXYZ, 1)
    numberOfSections = length(xSections)
    numberOfSlices = numberOfSections - 1
    surfacePerSlice = zeros(numberOfSlices)
    for node = 1 : numberOfBoundaryNodes
        x = boundaryXYZ[node,1]
        i = x * numberOfSlices + 1
        if i > numberOfSlices
            i = numberOfSlices
        end
        index = floor(Int, i)
        surfacePerSlice[index] += 1
    end
    surfacePerSlice *= totalSurface / numberOfBoundaryNodes
    return surfacePerSlice
end
=#

boundaryAreaWeight(adimensionalDistance) = ( 1.0 + adimensionalDistance ) / 2.0
function getBoundaryIntegralAndSurfacePerSlice(xSections, boundaryXYZ, boundaryFlux, boundarySpacing, totalSurface)
    numberOfBoundaryNodes = size(boundaryXYZ, 1)
    numberOfSections = length(xSections)
    numberOfSlices = numberOfSections - 1
    surfacePerSlice = zeros(numberOfSlices)
    fluxPerSlice    = zeros(numberOfSlices)
    xLastSection    = xSections[end]
    totalNodeArea   = 0f0
    for node = 1 : numberOfBoundaryNodes
        x       = boundaryXYZ[node,1]
        spacing = boundarySpacing[node]
        flux    = boundaryFlux[node]
        i = ( x / xLastSection ) * numberOfSlices + 1
        if i > numberOfSlices
            i = numberOfSlices
        end
        index = floor(Int, i)
        nodeArea = spacing ^ 2
        
        xSectionLeft  = xSections[index]
        xSectionRight = xSections[index+1]
        halfSpacing   = spacing / 2
        ΔxLeft  = x - xSectionLeft
        ΔxRight = xSectionRight - x
        w = 1.0
        if ΔxLeft < halfSpacing
            w = boundaryAreaWeight( ΔxLeft / halfSpacing )
            leftIndex = index - 1
            if leftIndex > 0
                leftArea = (1-w) * nodeArea
                surfacePerSlice[leftIndex] += leftArea
                fluxPerSlice[leftIndex] += leftArea * flux
            end
        end
        if ΔxRight < halfSpacing
            w = boundaryAreaWeight( ΔxRight / halfSpacing )
            rightIndex = index + 1
            if rightIndex <= numberOfSlices
                rightArea = (1-w) * nodeArea
                surfacePerSlice[rightIndex] += rightArea
                fluxPerSlice[rightIndex] += rightArea * flux
            end
        end
        centerArea = w * nodeArea
        surfacePerSlice[index] += centerArea
        fluxPerSlice[index] += centerArea * flux
    end
    surfaceToArea = totalSurface / sum(surfacePerSlice)
    surfacePerSlice *= surfaceToArea
    fluxPerSlice    *= surfaceToArea
    return surfacePerSlice, fluxPerSlice
end

function getInitialSolution(nodeData, geometryParameters)
    θ = zeros(nodeData.N_internal_nodes)
    for internalNodeId in eachindex(θ)
        globalNodeId = nodeData.internal2global_ix[internalNodeId]
        x = nodeData.xyz[globalNodeId,1]
        y = nodeData.xyz[globalNodeId,2]
        z = nodeData.xyz[globalNodeId,3]
        θ[internalNodeId], gx, gy, gz = getLevelSetValues(x, y, z, geometryParameters)
    end
    return θ
end

getVelocityModule(uvw) = sqrt.(uvw[1][1].^2 + uvw[2][1].^2 + uvw[3][1].^2)

function getInitialState(Ntarget, ReTarget, nearestDesignId)
    resultsFile = getResultsFileConstantTemperature(Ntarget, ReTarget, nearestDesignId)
    θ::Vector{Float64}, λ::Float64 = load(resultsFile, "Theta", "lambda")
    return θ, λ
end