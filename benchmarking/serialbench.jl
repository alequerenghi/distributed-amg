using Serialization
include("AMG.jl")

function main(matrixfile::String, θ=0.2, ω=1.0, interpolation_flag=2, outfilename="results.csv")

    amg, size_A = initialize(matrixfile, θ, ω, interpolation_flag)
    b = @benchmarkable AMG!($amg, 1, 1)
    t = run(b, evals=1, seconds=300, samples=100)
    save_trials_result(t, outfilename, matrixfile, size_A)

end

function initialize(matrixfile::String, θ, ω, f)
    A       = deserialize(matrixfile)
    A       = sparse(-A')
    amg     = AMG_initialize(A, θ, ω; interpolation_flag=f)
    size_A  = size(A, 1)
    return amg, size_A
end

function save_trials_result(t::BenchmarkTools.Trial,
                            outfilename::String,
                            matrix_name::String,
                            points::Integer)

    maxrss    = Sys.maxrss()      / 2^30
    commsize  = 1
    t_mean    = mean(t.times)     / 1e9
    t_min     = minimum(t.times)  / 1e9
    t_median  = median(t.times)   / 1e9
    mem_MB    = t.memory          / 1e9
    allocs    = t.allocs

    outfile_exists = isfile(outfilename)
    open(outfilename, "a") do io
        if !outfile_exists
            write(io, "Matrix,Points,MPI_Ranks,Mean_Time_s,Min_Time_s,",
                      "Median_time_s,Memory_MB,Allocations,Max_rss\n")
        end
        write(io, "$matrix_name,$points,$commsize,$t_mean,$t_min,$t_median,",
                  "$mem_MB,$allocs,$maxrss\n")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
