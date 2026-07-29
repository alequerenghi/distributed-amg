using Serialization
using BenchmarkTools
# using Extrae
include("../AMG.jl")

function main(matrixfile::String, θ=0.2, ω=1.0, interpolation_flag=2)

    amg, size_A = initialize(matrixfile, θ, ω, interpolation_flag, comm)
    b           = @benchmarkable AMG_MPI!($amg, 1, $comm, n_iter=1)
    t           = run(b, evals=1, seconds=300, samples=100)
    if MPI.Comm_rank(comm) == 0
        show(stdout, "text/plain", t)
    end
    job_id      = get(ENV, "SLURM_JOB_ID", "local") 
    outfilename = joinpath(homedir(), "output_slurm/results$job_id.csv")
    matrixname  = occursin(".bin", matrixfile) ? "NACA$size_A" : "Laplace_2D_9P$size_A"
    save_trials_result(t, outfilename, matrixname, size_A, comm)

end

function initialize(matrixfile::String, θ, ω, f, comm::MPI.Comm)
    amg     = deserialize("$matrixfile/amg_$(MPI.Comm_rank(comm)).bin")
    size_A  = parse(Int, split(split(matrixfile, "-")[1], "_")[end])
    # if 0 == MPI.Comm_rank(comm)
    #     if occursin(".bin", matrixfile)
    #         A     = deserialize(matrixfile)
    #         A     = sparse(-A')
    #     else
    #         A     = Laplace_2D_9P(parse(Int, matrixfile))
    #     end
    #     println(typeof(A))
    #     A         = convert(SparseMatrixCSC{Float64, Int32}, A)
    #     amg, perm = setup_MPI(A, comm; θ, ω, interpolation_flag=f)
    #     size_A    = size(A, 1)
    # else
    #     amg       = setup_MPI(nothing, comm)
    #     size_A    = 0
    # end
    # lvl = amg.levels[1]
    # CSR_mul_MPI!(lvl.b, randn(length(lvl.b)), lvl.layout, 1, comm)
    # lvl.x .= 0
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
    mem_MB    = t.memory      / 1e9
    allocs    = t.allocs
    raw_cpu   = Sys.cpu_info()[1].model
    cpu_model = strip(replace(raw_cpu, "," => " "))

    if 0 == MPI.Comm_rank(comm)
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
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Init()
    comm = MPI.COMM_WORLD

    # Extrae.init()

    main(ARGS...)

    # Extrae.finish()
end
