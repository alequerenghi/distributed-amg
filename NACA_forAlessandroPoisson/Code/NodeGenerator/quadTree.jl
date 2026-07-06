if !(@isdefined indexesQuadtreeX)
    const indexesQuadtreeX = Int8[1;-1; 1;-1]
    const indexesQuadtreeY = Int8[1; 1;-1;-1]
end 

mutable struct QuadTreeNodes
    xyMatrix::Matrix{Float32}
    lastNodeIndex::Int
    function QuadTreeNodes()
        initialNumberOfNodes = 1000
        xyMatrix = zeros(initialNumberOfNodes, 2)
        lastNodeIndex = 0
        return new(xyMatrix, lastNodeIndex)
    end
end
function ensureEnoughSpace!(qtNodes::QuadTreeNodes)
    xyMatrix = qtNodes.xyMatrix
    lastNodeIndex = qtNodes.lastNodeIndex
    maxNumberOfNodes = size(xyMatrix, 1)
    if lastNodeIndex > maxNumberOfNodes
        qtNodes.xyMatrix = [ xyMatrix ; xyMatrix ]
    end
    return nothing
end
function addNode!(qtNodes::QuadTreeNodes, x, y)
    qtNodes.lastNodeIndex += 1
    ensureEnoughSpace!(qtNodes)
    xyMatrix      = qtNodes.xyMatrix
    lastNodeIndex = qtNodes.lastNodeIndex
    xyMatrix[lastNodeIndex, 1] = x
    xyMatrix[lastNodeIndex, 2] = y
    return nothing
end
function getNodes(qtNodes::QuadTreeNodes)
    rows = 1 : qtNodes.lastNodeIndex
    return qtNodes.xyMatrix[rows,:]
end

function quadTree!(qtNodes, xCentroid, yCentroid, boxSize, spacingObject, geometryParameters)
    minimumBoxSize = spacingObject.minimumSpacing / 2
    if boxSize > minimumBoxSize
        halfBoxSize    = boxSize / 2
        quarterBoxSize = halfBoxSize / 2
        spacing = getBSpacing(xCentroid, yCentroid, spacingObject, geometryParameters)
        proceedRecursiveAnyway = boxSize > 32 * spacingObject.maximumSpacing
        if proceedRecursiveAnyway
            numberOfNodesInBox = 1f4
        else
            numberOfNodesInBox = 1.155f0 * ( boxSize / spacing ) ^ 2
        end
        if numberOfNodesInBox < 64.5f0
            intNumberOfNodesInBox = trunc(Int, numberOfNodesInBox + 0.5f0)
            for muteIndex = 1 : intNumberOfNodesInBox
                xNode = xCentroid + (2*rand(Float32)-1) * halfBoxSize
                yNode = yCentroid + (2*rand(Float32)-1) * halfBoxSize
                newNodeIsInside = isInside(xNode, yNode, geometryParameters)
                if newNodeIsInside
                    addNode!(qtNodes, xNode, yNode)
                end
            end
        else
            for subbox = 1 : 4
                newXCentroid = xCentroid + indexesQuadtreeX[subbox] * quarterBoxSize
                newYCentroid = yCentroid + indexesQuadtreeY[subbox] * quarterBoxSize
                quadTree!(qtNodes, newXCentroid, newYCentroid, halfBoxSize, spacingObject, geometryParameters)
            end
        end
    end
    return nothing
end

function getQuadTreeGeneratedNodes(spacingObject, geometryParameters)
    qtNodes = QuadTreeNodes()
    xStart = ( geometryParameters.xMin + geometryParameters.xMax ) / 2
    yStart = ( geometryParameters.yMin + geometryParameters.yMax ) / 2
    Δx = geometryParameters.xMax - geometryParameters.xMin
    Δy = geometryParameters.yMax - geometryParameters.yMin
    boxSize = max(Δx, Δy)
    quadTree!(qtNodes, xStart, yStart, boxSize, spacingObject, geometryParameters)
    xyNodes = getNodes(qtNodes)
    return xyNodes
end