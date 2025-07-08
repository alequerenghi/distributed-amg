struct Monitor
    name  ::String
    value
    format::Symbol
end

function formatString(value::Number, format::Symbol)
    if format == :int
        str = @sprintf("%d", value)
    elseif format == :float
        str = @sprintf("%.5f", value)
    elseif format == :exp
        str = @sprintf("%.3e", value)
    end
    return str
end

function formatString(values::AbstractArray, format::Symbol)
    str = ""
    for value in values
        str = str * " " * formatString(value, format)
    end
    str = "(" * str * ")"
    return str
end

function getEqualizedLenghtStrings(stringA, stringB)
    lengthDifference = length(stringB) - length(stringA)
    if lengthDifference > 0
        whiteSpaces = repeat(" ", lengthDifference)
        stringA = whiteSpaces * stringA
    else
        whiteSpaces = repeat(" ", -lengthDifference)
        stringB = whiteSpaces * stringB
    end
    return stringA, stringB
end

function printSolutionMonitors(timestep, monitors)
    valuesString = ""
    namesString  = ""
    for monitor in monitors
        valueString = formatString(monitor.value, monitor.format)
        valueString, nameString = getEqualizedLenghtStrings(valueString, monitor.name)
        valuesString = valuesString * valueString * " "
        namesString  = namesString * nameString * " "
    end
    if (timestep % 20) == 1
        println(" ")
        println(namesString)
    end
    println(valuesString)
    return nothing
end