function getReferenceVelocity(ffSolution, ffBoundaryData,
                              nodeData::NodeData, spacePartition::SpacePartition, spacingParameters::SpacingParameters,
                              RBFFDparametersField::RBF_FD_parameters; 
                              Nx=65, Nyz=200)

    u = ffSolution.uvw[1][1]
    cartesianPlaneYZ = CartesianPlaneYZ(0, Nyz)
    x1 = maximum(nodeData.xyz[:,1]) - 1
    x0 = x1 - 1
    xSections = range(x0, x1, length=Nx)[1:end-1]
    integral = 0.0
    area     = 0.0
    for x in xSections
        cartesianPlaneYZ.x[1] = x
        updateInside!(cartesianPlaneYZ, nodeData, spacePartition, spacingParameters)
        ∂section, sectionIndices = RBF_FD_bulk(RBFFDparametersField, nodeData, ffBoundaryData.uvw[1], spacePartition, cartesianPlaneYZ)
        uSection = ∂section.A_unknown * u
        setFieldFromVector!(cartesianPlaneYZ, uSection, sectionIndices)
        dI, dA = getFieldIntegral(cartesianPlaneYZ)
        integral += dI
        area     += dA
    end
    u0 = integral / area
    return u0
end

function getIntegralsOnSections(f, boundaryData,
                                nodeData::NodeData, spacePartition::SpacePartition, spacingParameters::SpacingParameters,
                                RBFFDparametersField::RBF_FD_parameters, xSections; Nyz=200)

    cartesianPlaneYZ = CartesianPlaneYZ(0, Nyz)
    Nx = length(xSections)
    integralsOnSections = zeros(Nx)
    for ix = eachindex(xSections)
        cartesianPlaneYZ.x[1] = xSections[ix]
        updateInside!(cartesianPlaneYZ, nodeData, spacePartition, spacingParameters)
        ∂section, sectionIndices = RBF_FD_bulk(RBFFDparametersField, nodeData, boundaryData, spacePartition, cartesianPlaneYZ)
        fSection = ∂section.A_unknown * f
        setFieldFromVector!(cartesianPlaneYZ, fSection, sectionIndices)
        dI, dA = getFieldIntegral(cartesianPlaneYZ)
        integralsOnSections[ix] = dI
    end
    #integralsOnSections[end] = integralsOnSections[1]
    return integralsOnSections
end

function getBulkValuesOnSections(f, u, boundaryData,
                                 nodeData::NodeData, spacePartition::SpacePartition, spacingParameters::SpacingParameters,
                                 RBFFDparametersField::RBF_FD_parameters, xSections; Nyz=200)

    cartesianPlaneYZ = CartesianPlaneYZ(0, Nyz)
    Nx = length(xSections)
    bulkValuesOnSections = zeros(Nx)
    for ix = eachindex(xSections)
        cartesianPlaneYZ.x[1] = xSections[ix]
        updateInside!(cartesianPlaneYZ, nodeData, spacePartition, spacingParameters)
        ∂section, sectionIndices = RBF_FD_bulk(RBFFDparametersField, nodeData, boundaryData, spacePartition, cartesianPlaneYZ)
        
        fSection = ∂section.A_unknown * (u .* f)
        setFieldFromVector!(cartesianPlaneYZ, fSection, sectionIndices)
        ufIntegral, dA = getFieldIntegral(cartesianPlaneYZ)

        fSection = ∂section.A_unknown * (u)
        setFieldFromVector!(cartesianPlaneYZ, fSection, sectionIndices)
        uIntegral, dA = getFieldIntegral(cartesianPlaneYZ)

        bulkValuesOnSections[ix] = ufIntegral / uIntegral
    end
    #bulkValuesOnSections[end] = bulkValuesOnSections[1]
    return bulkValuesOnSections
end

getReynolds(referenceVelocity, hydraulicDiameter, kinematicViscosity) = referenceVelocity * hydraulicDiameter / kinematicViscosity
function getFanning(referenceVelocity, pressureGradient, inletArea, surface)
    τ = pressureGradient * inletArea / surface
    f = 2*τ / referenceVelocity^2
    return f
end

function getResultsValues(ffSolution, ffBoundaryData, ffParameters, px,
                          nodeData, spacePartition, spacingParameters, geometryParameters,
                          RBFFDparametersField)
    referenceVelocity = getReferenceVelocity(ffSolution, ffBoundaryData,
                                             nodeData, spacePartition, spacingParameters, RBFFDparametersField, Nx=11)
    Re = getReynolds(referenceVelocity, geometryParameters.referenceLength, ffParameters.ζDu)
    fanning = getFanning(referenceVelocity, px, geometryParameters.inletArea, geometryParameters.surfaceArea)
    return Re, fanning
end

function getModuleSectionInternalIndices(nodeData, xSection)
    numberSectionNodes = 0
    tol = 1e-5
    x1 = xSection - tol
    x2 = xSection + tol
    for internalId = 1 : nodeData.N_internal_nodes
        globalId = nodeData.internal2global_ix[internalId]
        xNode = nodeData.xyz[globalId,1]
        if x1 < xNode < x2
            numberSectionNodes += 1
        end
    end
    isOnSection = zeros(Bool, nodeData.N_internal_nodes)
    for internalId = 1 : nodeData.N_internal_nodes
        globalId = nodeData.internal2global_ix[internalId]
        xNode = nodeData.xyz[globalId,1]
        if x1 < xNode < x2
            isOnSection[internalId] = true
        end
    end
    return isOnSection
end

struct pressureGradientIndices
    ix1::Vector{Bool}
    ix2::Vector{Bool}
     Δx::Float64
end

function getPressureGradientIndices(nodeData, xSection1, xSection2)
    ix1 = getModuleSectionInternalIndices(nodeData, xSection1)
    ix2 = getModuleSectionInternalIndices(nodeData, xSection2)
    Δx  = abs(xSection2 - xSection1)
    return pressureGradientIndices(ix1, ix2, Δx)
end

function getPressureGradient(p, pressureIndices::pressureGradientIndices)
    dpVector = ( p[pressureIndices.ix1] - p[pressureIndices.ix2] ) / pressureIndices.Δx
    dp = sum(dpVector) / length(dpVector)
    return abs(dp)
end
