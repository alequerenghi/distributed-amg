using Printf
using JLD
#using DelimitedFiles

function progressBar(doneWork, totalWork)
    if doneWork % floor( totalWork / 10 ) == 0
#        print("=")
    end
end

getMainResultsPath() = "results"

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

#writedlm("out.dat", Float32.(xy), ',')

#=
function write_array(A::AbstractArray{TA}, file_name::String) where TA <: Integer
#    A = [ @sprintf("%d", A[i]) for i in CartesianIndices(A) ]
    open(file_name, "w") do io
        writedlm(io, A, " ")
    end
end
function write_array(A::AbstractArray{TA}, file_name::String) where TA <: AbstractFloat
#    A = [  @sprintf("%+.12E", A[i]) for i in CartesianIndices(A) ]
    open(file_name, "w") do io
        writedlm(io, A, " ")
    end
end

function copy_files(src::AbstractString, dest::AbstractString)
    L_src = length(src)
    for (root, dirs, files) in walkdir(src)
        for file in files
            dest_path = dest * root[(L_src+1):end]
            src_file  =      root * "/" * file
            dest_file = dest_path * "/" * file
            if !isdir(dest_path) ; mkpath(dest_path) ; end
            cp(src_file, dest_file, force=true)
        end
    end
end


function add_extension(filename, extension)
    while startswith(extension, ".")
        extension = extension[2:end]
    end
    return filename * "." * extension
end
=#
