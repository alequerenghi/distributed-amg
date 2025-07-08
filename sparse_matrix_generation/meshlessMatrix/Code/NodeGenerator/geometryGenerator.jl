struct FullGeometry
    nodeData::NodeData
    spacePartition::SpacePartition
    geometryParameters::GeometryParameters
    spacingParameters::SpacingParameters
end

function readFullGeometry(nodeDataFile)::FullGeometry
    fullGeometry = load(nodeDataFile, "fullGeometry")
    return fullGeometry
end

function saveFullGeometry(nodeDataFile, fullGeometry::FullGeometry)
    ensureFileCanBeWritten(nodeDataFile)
    save(nodeDataFile, "fullGeometry", fullGeometry)
    return nothing
end

function generateFullGeometry(TPMStype, N_target, numberOfModules)::FullGeometry
    geometryParameters = GeometryParameters(TPMStype, periodic=[true,true,true])

    # Spacing parameters
    s_max = 0.025 # starting, reference
    s_min = s_max / 2.5
    λ     = 8
    spacingParameters = SpacingParameters(s_min=s_min, s_max=s_max, λ=λ)

    # Determination of reference spacing & generation
    out_layer = 0.1f0 # 0.2f0
    nodes = k_tree_node_generation(geometryParameters, spacingParameters, out_layer)
    N_ref = size(nodes, 1)
    spacingParameters.s_min_max ./= cbrt( N_target / N_ref )
    nodes = k_tree_node_generation(geometryParameters, spacingParameters, out_layer)

    # Refinement
    n_iterations       = 100 # 100
    n_neighbors        = 36.0f0
    multiplier         = 0.14f0 # 0.12
    denominator_factor = 0.175f0 # 0.175f0
    projection_layer   = 0.20f0 # solo per l'ultima iterazione 0.35
    refinement_parameters = RefinementParameters(n_iterations, n_neighbors, multiplier, denominator_factor, projection_layer)
    nodeData, spacePartition = node_refinement!(nodes, geometryParameters, spacingParameters, refinement_parameters)
    nodeData, spacePartition = getStreamwiseRepetitions(nodeData, spacePartition, numberOfModules)

    return FullGeometry(nodeData, spacePartition, geometryParameters, spacingParameters)
end

function writeNodesToMATLAB(nodeData::NodeData)
    MATLABpath = getMATLABpath()
    for fieldSymbol in fieldnames(NodeData)
        fieldValue = getfield(nodeData, fieldSymbol)
        if isa(fieldValue, AbstractArray)
            fieldName = String(fieldSymbol)
            fileName = joinpath(MATLABpath, fieldName * ".dat")
            write_array(fieldValue, fileName)
        end
    end
    return nothing
end

function getFullGeometry(TPMStype, nodeDataFile, generate_nodes, N_target;
                         writeNodesToMATLABflag=false, numberOfModules=1)::FullGeometry
    if generate_nodes
        fullGeometry = generateFullGeometry(TPMStype, N_target, numberOfModules)
        saveFullGeometry(nodeDataFile, fullGeometry)
    else
        fullGeometry = readFullGeometry(nodeDataFile)
    end
    printNodeDataInfo(fullGeometry.nodeData)
    if writeNodesToMATLABflag
        writeNodesToMATLAB(fullGeometry.nodeData)
    end
    return fullGeometry
end

function getFullGeometryComponents(fullGeometry::FullGeometry)
    return fullGeometry.nodeData,
           fullGeometry.spacePartition,
           fullGeometry.geometryParameters,
           fullGeometry.spacingParameters
end