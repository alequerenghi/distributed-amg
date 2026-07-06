using Serialization
include("AMG.jl")

function main(matrixfile::String, θ=0.2, ω=1.0, interpolation_flag=2, outfilename="results.csv")
    MPI.Init()
    comm = MPI.COMM_WORLD

    amg, size_A = initialize(matrixfile, θ, ω, interpolation_flag, comm)
    b = @benchmarkable AMG_MPI!($amg, 1, $comm, n_iter=1)
    t = run(b, evals=1, seconds=300, samples=100)
    save_trials_result(t, outfilename, matrixfile, size_A, comm)

    MPI.Finalize()
end

function initialize(matrixfile::String, θ, ω, f, comm::MPI.Comm)
    if 0 == MPI.Comm_rank(comm)
        A         = deserialize(matrixfile)
        A         = sparse(-A')
        amg, perm = setup_MPI(A, comm; θ, ω, interpolation_flag=f)
        size_A    = size(A, 1)
    else
        amg       = setup_MPI(nothing, comm)
        size_A    = 0
    end
    return amg, size_A
end

function save_trials_result(t::BenchmarkTools.Trial,
                            outfilename::String,
                            matrix_name::String,
                            points::Integer,
                            comm::MPI.Comm)

    maxrss    = Sys.maxrss() / 2^30
    maxrss    = MPI.Reduce(maxrss, MPI.MAX, comm)
    commsize  = MPI.Comm_size(comm)
    t_mean    = mean(t.times)     / 1e9
    t_min     = minimum(t.times)  / 1e9
    t_median  = median(t.times)   / 1e9
    mem_MB    = t.memory      / 1e9
    allocs    = t.allocs

    if 0 == MPI.Comm_rank(comm)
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
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
