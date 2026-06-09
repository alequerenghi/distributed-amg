using WriteVTK

function writeBoundaryDataToVtuFile(filename0::AbstractString, nodeData::NodeData)
    id = :boundaryData
    filename = "$filename0,$id"
    points = nodeData.xy[nodeData.is_boundary,:]'
    numberOfPoints = size(points, 2)
    cells = [MeshCell(VTKCellTypes.VTK_VERTEX, (i,)) for i = 1:numberOfPoints]
    ensureFileCanBeWritten(filename)
    vtk_grid(filename, points, cells) do vtk
        vtk["normals", VTKPointData()] = [ nodeData.boundary_normals 0*nodeData.boundary_normals[:,1] ]' 
        vtk["patchId", VTKPointData()] = Int32.(nodeData.boundary_node_id)
    end
    return nothing
end

function writeInternalDataToVtuFile(filename0::AbstractString, nodeData::NodeData)
    id = :internalData
#    filename = filename0 * @sprintf(",%s.vtu", id)
    points = nodeData.xy[.!nodeData.is_boundary,:]'
    numberOfPoints = size(points, 2)
    cells = [MeshCell(VTKCellTypes.VTK_VERTEX, (i,)) for i = 1:numberOfPoints]
    ensureFileCanBeWritten(filename0)
    vtk_grid(filename0, points, cells) do vtk
        vtk["spacing", VTKPointData()] = Float32.(nodeData.spacing[.!nodeData.is_boundary])
        vtk["wallDistance", VTKPointData()] = Float32.(nodeData.distanceToClosestWall)
    end
    return nothing
end

function writeNodeDataToVtuFile(filename0::AbstractString, nodeData::NodeData)
    writeBoundaryDataToVtuFile(filename0, nodeData)
    writeInternalDataToVtuFile(filename0, nodeData)
    return nothing
end
