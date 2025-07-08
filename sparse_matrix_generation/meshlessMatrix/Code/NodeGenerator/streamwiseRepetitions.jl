function repeatVectorAndOutlet(v, numberOfRepetitions, inletSectionIndices)
    vOut = [ repeat(v, numberOfRepetitions) ; v[inletSectionIndices] ]
    return vOut
end

function repeatX(xyz, numberOfRepetition)
    xyzToAdd = copy(xyz)
    for r = 2 : numberOfRepetition
        xyzToAdd[:,1] .+= 1
        xyz = [ xyz ; xyzToAdd ]
    end
    return xyz
end

function getStreamwiseRepetitions(nodeDataIn, spacePartition, numberOfRepetitions)
    tolX = 1f-4
    xyz = nodeDataIn.xyz

    fullBoundaryNormals = zeros(Float32, nodeDataIn.N_total_nodes, 3)
    fullBoundaryNormals[nodeDataIn.is_boundary,:] .= nodeDataIn.boundary_normals

    fullBoundaryNodeId = zeros(Int8, nodeDataIn.N_total_nodes)
    fullBoundaryNodeId[nodeDataIn.is_boundary] .= nodeDataIn.boundary_node_id

    inletSectionIndices = xyz[:,1] .< tolX
    xOutlet = numberOfRepetitions
    xyzOutlet = xyz[inletSectionIndices,:]
    xyzOutlet[:,1] .= xOutlet
    xyz                 = [ repeatX(xyz,                numberOfRepetitions) ; xyzOutlet ]
    fullBoundaryNormals = [ repeat(fullBoundaryNormals, numberOfRepetitions) ; fullBoundaryNormals[inletSectionIndices,:] ]
    fullBoundaryNodeId = repeatVectorAndOutlet(fullBoundaryNodeId, numberOfRepetitions, inletSectionIndices)
    spacing            = repeatVectorAndOutlet(nodeDataIn.spacing, numberOfRepetitions, inletSectionIndices)

    newInletIndices = ( xyz[:,1] .< tolX ) .& ( fullBoundaryNodeId .== 0 )
    fullBoundaryNodeId[newInletIndices] .= 2
    fullBoundaryNormals[newInletIndices,1] .= -1

    newOutletIndices = ( xyz[:,1] .> (xOutlet-tolX) ) .& ( fullBoundaryNodeId .== 0 )
    fullBoundaryNodeId[newOutletIndices] .= 3
    fullBoundaryNormals[newOutletIndices,1] .= 1

    newIsBoundary      = fullBoundaryNodeId .!= 0
    newBoundaryNodeId  = fullBoundaryNodeId[newIsBoundary]
    newBoundaryNormals = fullBoundaryNormals[newIsBoundary,:]

    boundaryDictionary = Dict(:TPMS   => 1,
                              :inlet  => 2,
                              :outlet => 3)

    nodeData = NodeData(xyz, spacing, newIsBoundary, newBoundaryNodeId, boundaryDictionary, newBoundaryNormals)

    Ny = spacePartition.cell_subdivisions[2]
    periodic = spacePartition.periodic
    periodic[1] = false
    spacePartition = SpacePartition(numberOfRepetitions*Ny, Ny, Ny, nodeData.N_total_nodes, periodic=periodic)
    space_inversion!(spacePartition, nodeData.xyz)
    
    return nodeData, spacePartition
end