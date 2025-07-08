function getIndexIntersection(values, queryValue)
    if queryValue <= values[1]
        return 1
    end
    if queryValue >= values[end]
        return length(values)-1
    end
    i = 0
    iIntersection = i
    intersection = false
    while !intersection 
        i += 1
        v1 = values[i]
        v2 = values[i+1]
        if (v1 <= queryValue ) && (queryValue <= v2)
            intersection = true
            iIntersection = i
        end
    end
    return iIntersection
end

function interpolate(xValues, yValues, xQuery)
    yQuery = 0*xQuery
    for i in eachindex(xQuery)
        x = xQuery[i]
        i1 = getIndexIntersection(xValues, x)
        i2 = i1 + 1
        x1 = xValues[i1]
        x2 = xValues[i2]
        yQuery[i] = yValues[i1] + (yValues[i2]-yValues[i1])*(x-x1)/(x2-x1)
    end
    return yQuery
end
