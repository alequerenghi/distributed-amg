using Serialization
using BenchmarkTools
include("../AMG.jl")

function main(matrixfile::String, θ=0.2, ω=1.0, interpolation_flag=2)

    amg, size_A = initialize(matrixfile, θ, ω, interpolation_flag)
    b           = @benchmarkable AMG!($amg, 1, 1)
    t           = run(b, evals=1, seconds=300, samples=100)
    show(stdout, "text/plain", t)
    job_id      = get(ENV, "SLURM_JOB_ID", "local")
    outfilename = joinpath(homedir(), "output_slurm/results$job_id.csv")
    matrixname  = occursin(".bin", matrixfile) ? "NACA$size_A" :  "Laplace_2D_9P$size_A"
    save_trials_result(t, outfilename, matrixname, size_A)

end

function initialize(matrixfile::String, θ, ω, f)
    if occursin(".bin", matrixfile)
        A   = deserialize(matrixfile)
        A   = sparse(-A')
    else
        A	  = Laplace_2D_9P(parse(Int, matrixfile))
    end
    A       = convert(SparseMatrixCSC{Float64, Int32}, A)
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
    mem_MB    = t.memory          / 1e9
    allocs    = t.allocs
    raw_cpu   = Sys.cpu_info()[1].model
    cpu_model = strip(replace(raw_cpu, "," => " "))

    outfile_exists = isfile(outfilename)
    open(outfilename, "a") do io
        if !outfile_exists
            write(io, "CPU_Model,Matrix,Points,MPI_Ranks,Time,Memory_MB,Allocations,",
                      "Max_rss\n")
        end
        for t_ns in t.times
            t_sec = t_ns / 1e9
            write(io, "$cpu_model,$matrix_name,$points,$commsize,$t_sec,",
                      "$mem_MB,$allocs,$maxrss\n")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__

    main(ARGS...)
end
