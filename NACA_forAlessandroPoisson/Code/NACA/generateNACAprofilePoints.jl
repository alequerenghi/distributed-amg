using DataFrames, CSV

function yNACA(NACA00xx, x)
    t = NACA00xx / 100
    fx = 0.2969 * x^0.5 - 0.1281 * x - 0.3516 * x^2 + 0.2843 * x^3 - 0.1015 * x^4
    if x == 1
        fx = 0.0
    end
    y = 5*t * fx
    return y
end

function getXYvalues(yFunction::Function, numberOfPointsAlongX)
    xValues = range(0, 1, length = numberOfPointsAlongX)
    yValues = zeros(numberOfPointsAlongX)
    for i = eachindex(xValues)
        xi = xValues[i]
        yValues[i] = yFunction(xi)
    end
    return xValues, yValues
end

segmentLength(x1, y1, x2, y2) = sqrt( (x2-x1)^2 + (y2-y1)^2 )
function getUniformCurvilinearCoordinateXYvalues(xValues::AbstractVector, yValues::AbstractVector, numberOfUniformPoints)
    numberOfPoints = length(xValues)
    curvilinearCoordinate = zeros(numberOfPoints)
    for i = eachindex(xValues)[2:end]
        thisX = xValues[i]
        thisY = yValues[i]
        iPrev = i - 1
        prevX = xValues[iPrev]
        prevY = yValues[iPrev]
        thisArcLength = segmentLength(prevX, prevY, thisX, thisY)
        curvilinearCoordinate[i] = curvilinearCoordinate[iPrev] + thisArcLength
    end
    curvilinearLength = curvilinearCoordinate[end]
    curvilinearCoordinate ./= curvilinearLength
    targetNormalizedCurvilinearCoordinate = range(0, 1, length = numberOfUniformPoints)
    targetNormalizedCurvilinearCoordinate = targetNormalizedCurvilinearCoordinate .^ 2
    targetX = zeros(numberOfUniformPoints)
    targetY = copy(targetX)
    iTarget = 1
    sTarget = targetNormalizedCurvilinearCoordinate[iTarget]
    for iSource = eachindex(curvilinearCoordinate)
        sSource = curvilinearCoordinate[iSource]
        if sSource >= sTarget
            targetX[iTarget] = xValues[iSource]
            targetY[iTarget] = yValues[iSource]
            iTarget += 1
            if iTarget > numberOfUniformPoints
                iTarget = numberOfUniformPoints
            end
            sTarget = targetNormalizedCurvilinearCoordinate[iTarget]
        end
    end
    return targetX, targetY
end

function getUniformCurvilinearCoordinateXYvalues(yFunction::Function, numberOfUniformPoints)
    numberOfPointsAlongX = 100 * numberOfUniformPoints
    xValues, yValues = getXYvalues(yFunction, numberOfPointsAlongX)
    curvilinearCoordinate = getUniformCurvilinearCoordinateXYvalues(xValues, yValues, numberOfUniformPoints)
    return curvilinearCoordinate
end

toMillimeters(v) = 1000*v

thisNACA(x) = yNACA(12, x)
numberOfUniformPoints = 20
x, y = getUniformCurvilinearCoordinateXYvalues(thisNACA, numberOfUniformPoints)
id = zeros(Int, length(x))

txtFilename = "NACAprofile.txt"
df = DataFrame(id = id, x = toMillimeters(x), y = toMillimeters(y)) #  
header = "polyline=false"
CSV.write(txtFilename, df, delim = ' ', writeheader = false)
content = read(txtFilename, String)
open(txtFilename, "w") do io
#    println(io, header)
    write(io, content)
end
