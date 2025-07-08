using Printf
using JLD
using DelimitedFiles
using DataFrames, CSV

function progress_bar(iteration, N_iterations)
    if iteration % floor( N_iterations / 10 ) == 0
        @printf("=") #▄█ 	▇▃
    end
end

function write_array(A::AbstractArray{TA}, file_name::String) where TA <: Integer
    ensureFileCanBeWritten(file_name)
    A = [ @sprintf("%d", A[i]) for i in CartesianIndices(A) ]
    open(file_name, "w") do io
        writedlm(io, A, ",")
    end
end
function write_array(A::AbstractArray{TA}, file_name::String) where TA <: AbstractFloat
    ensureFileCanBeWritten(file_name)
    A = [  @sprintf("%+.12E", A[i]) for i in CartesianIndices(A) ]
    open(file_name, "w") do io
        writedlm(io, A, ",")
    end
end

function writeMatrix(fileName::AbstractString, M::AbstractArray{T}) where T<:Real
    ensureFileCanBeWritten(fileName)
    return writedlm(fileName, M, ',')
end
function readMatrix(fileName::AbstractString, ::Type{T})::Matrix{T} where T<:Real
    return readdlm(fileName, ',', T, '\n')
end

function ensurePathExists(myPath)
    if !isdir(myPath)
        mkpath(myPath)
    end
    return nothing
end

function ensureFileCanBeWritten(myFile)
    directoryPart = splitdir(myFile)[1]
    ensurePathExists(directoryPart)
    return nothing
end

getNumberOfNodes(nodesIndex) = (Int(1e5) * [2, 4, 8, 16])[nodesIndex]

getNodeDataId(N, numberOfModules) = @sprintf("N%d_%dmodules", round(N), numberOfModules)
      getReId(Re)                 = @sprintf("Re%06d", round(Re))

getNodeDataPath() = "NodeData"
getNodeDataBasename(N, numberOfModules) = joinpath(getNodeDataPath(), getNodeDataId(N, numberOfModules))
    getNodeDataFile(N, numberOfModules) = getNodeDataBasename(N, numberOfModules) * ".jld"

getResultsMainPath() = "Results"
    getResultsPath(N, numberOfModules, Re) = joinpath(getResultsMainPath(), getNodeDataId(N, numberOfModules), getReId(Re))
getResultsBasename(N, numberOfModules, Re, whichResults::AbstractString) = joinpath(getResultsPath(N, numberOfModules, Re), whichResults)
    getResultsFile(N, numberOfModules, Re, whichResults::AbstractString) = getResultsBasename(N, numberOfModules, Re, whichResults) * ".jld"
        getCSVFile(N, numberOfModules, Re, whichResults::AbstractString) = getResultsBasename(N, numberOfModules, Re, whichResults) * ".csv"

getMATLABpath() = "MATLAB"

#=
function writeOutputs(designId, outputs)
    fileName = getModeFrontierDataOutFile(designId)
    write_array(outputs, fileName)
    return nothing
end

function getNearestDesignIdAndPx(problemParameters)
    N = getNumberOfNodes(problemParameters.nodesIndex)
    Re = problemParameters.Re
    modeFrontierPath = getModeFrontierDataInOutPath()
    filesInModeFrontierPath = readdir(modeFrontierPath)
    minDistance = 1e10
    nearestDesignId = 0
    px = 0.0
    for file in filesInModeFrontierPath
        fullFile = joinpath(modeFrontierPath, file)
        if isfile(fullFile)
            if endswith(file, ".out")
                designIdString = splitext(file)[1]
                designId = parse(Int, designIdString)
                CSVFile = getCSVFile(N, Re, designId)
                if isfile(CSVFile)
                    CSVData = CSV.read(CSVFile, DataFrame)
                    if CSVData.converged[1]
                        JLDFile = getResultsFile(N, Re, designId)
                        if isfile(JLDFile)
                            designFile = getDesignFile(N, Re, designId)
                            thisDesignVaiables = readMatrix(designFile, Float64)[:]
                            thisDistance = norm(thisDesignVaiables - problemParameters.designVariables)
                            if thisDistance < minDistance
                                minDistance     = thisDistance
                                nearestDesignId = designId
                                px              = CSVData.px[1]
                            end
                        end
                    end
                end
            end
        end
    end
    return nearestDesignId, px
end
=#