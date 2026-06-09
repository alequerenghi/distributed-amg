using MPI
using SparseArrays
using Serialization
using HYPRE
using BenchmarkTools
using Statistics
using Printf
include("../src/poisson_2D_matrices.jl")

function main(matrix_filename::String)
    # 1. Initialize MPI and the HYPRE runtime
    MPI.Init()
    HYPRE.Init()

    comm = MPI.COMM_WORLD
    myrank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    # 2. Load the exact same serialized matrix
    # To avoid complex master-worker I/O logic, every rank reads the file
    # and slices out its respective global row segment.

    if endswith(matrix_filename, ".bin")
        A_global = deserialize(matrix_filename)
        A_global = sparse(-A_global)
    else
        A_global = Laplace_2D_9P(parse(Int, matrix_filename))
    end
    size_A    = size(A_global, 1)
    b_global = A_global * randn(size(A_global, 2))
    N = size(A_global, 1)

    # 3. Calculate uniform global row boundaries for this rank (1-indexed)
    rows_per_rank = div(N, nranks)
    rem_rows = rem(N, nranks)

    if myrank < rem_rows
        ilower = myrank * (rows_per_rank + 1) + 1
        iupper = ilower + rows_per_rank
    else
        ilower = myrank * rows_per_rank + rem_rows + 1
        iupper = ilower + rows_per_rank - 1
    end

    # 4. Initialize parallel HYPRE IJ objects
    A_hypre = HYPREMatrix(comm, ilower, iupper)
    b_hypre = HYPREVector(comm, ilower, iupper)
    # x_hypre = HYPREVector(comm, ilower, iupper)

    # 5. Efficient Parallel Assembly
    # SparseMatrixCSC is column-compressed. Iterating over rows is slow.
    # Transposing first makes row-access lightning fast through the columns of At.
    At = sparse(A_global')

    A_assembler = HYPRE.start_assemble!(A_hypre)
    b_assembler = HYPRE.start_assemble!(b_hypre)

    for row in ilower:iupper
        nz_idx = nzrange(At, row)
        cols = At.rowval[nz_idx]
        vals = At.nzval[nz_idx]
        
        # HYPRE.assemble! requires a Matrix wrapper for row values
        vals_mat = reshape(vals, 1, length(vals))
        HYPRE.assemble!(A_assembler, [row], cols, vals_mat)
        
        # Setup a random Right-Hand Side (avoids denormalized floating-point slows)
        HYPRE.assemble!(b_assembler, [row], [b_global[row]])
    end

    # Finalize the parallel data structures and sync across network interfaces
    HYPRE.finish_assemble!(A_assembler)
    HYPRE.finish_assemble!(b_assembler)

    # 6. Configure BoomerAMG to match your exact experiment constraints
    # By setting MaxIter = 1, we force it to run exactly 1 V-cycle per call
        amg_solver = HYPRE.BoomerAMG(;
        Tol = 0,
        MaxIter = 1,       # CRITICAL: Forces exactly 1 V-cycle to match your AMG tests
        PrintLevel = 0,     # Set to 1 or# 2. Algorithmic Matching (Crucial for your thesis)
        # Match this to your Julia code's coarsening strategy
        CoarsenType = 1,       # 1 = Classical Ruge-Stuben, 6 = Falgout, 10 = HMIS
        
        # Match this to your interpolation strategy
        InterpType = 0,        # 0 = Classical Modified, 6 = Extended+i
        
        # Match your smoother
        RelaxType = 0,         # 0 = Jacobi, 3 = Hybrid Gauss-Seidel
        NumSweeps = 1,         # Ensure it only does 1 pre/post smoothing step per level
        
        # Match your geometry cutoff
        StrongThreshold = 0.25 # The cutoff for strong connections (usually 0.25 for 2D) 2 if you want to verify HYPRE's internal logs
    )

    # 7. Execute the Safe MPI Benchmark Loop
    x_hypre = zero(b_hypre)

    HYPRE.solve!(amg_solver, x_hypre, A_hypre, b_hypre)
    b = @benchmarkable HYPRE.solve!($amg_solver, $x_hypre, $A_hypre, $b_hypre)
    t = run(b, evals=1, samples=100, seconds=300)
    if 0 == MPI.Comm_rank(comm)
        show(stdout, "text/plain", t)
    end
    job_id      = get(ENV, "SLURM_JOB_ID", "local") 
    outfilename = "/u/aquerenghi/output_slurm/results$job_id.csv"
    matrixname  = occursin(".bin", matrix_filename) ? "NACA$size_A" : "Laplace_2D_9P$size_A"
    save_trials_result(t, outfilename, matrixname, size_A, comm)
    # 8. Compute and Report Scalability Statistics
    # local_mean_time = mean(trial.times) / 1e9
    # local_min_time  = minimum(trial.times) / 1e9
    # 
    # # The true runtime of a parallel job is bound by the slowest rank
    # global_mean_time = MPI.Allreduce(local_mean_time, MPI.MAX, comm)
    # global_min_time  = MPI.Allreduce(local_min_time, MPI.MAX, comm)
    # 
    # if myrank == 0
    #     println("\n=========================================")
    #     println("--- HYPRE BoomerAMG V-Cycle Benchmark ---")
    #     println("=========================================")
    #     @printf("MPI Ranks         : %d\n", nranks)
    #     @printf("Matrix Dimension  : %d x %d\n", N, N)
    #     @printf("Global Mean Time  : %.6f s\n", global_mean_time)
    #     @printf("Global Min Time   : %.6f s\n", global_min_time)
    #     println("-----------------------------------------")
    # end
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
    main(ARGS[1])
end
