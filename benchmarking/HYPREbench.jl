using MPI
using SparseArrays
using Serialization
using HYPRE
using HYPRE.LibHYPRE
using BenchmarkTools
using Statistics
using Printf
include("../src/poisson_2D_matrices.jl")

# Helper function to cleanly assemble the local HYPRE matrix from raw arrays
function assemble_local_hypre!(A_assembler, b_assembler, ilower, iupper, colptr, rowval, nzval, b_vals)
    for (i, row) in enumerate(ilower:iupper)
        start_idx = colptr[i]
        end_idx = colptr[i+1] - 1
        
        if start_idx <= end_idx
            cols = rowval[start_idx:end_idx]
            
            # 1. Cast to Float64 to prevent the InexactError
            vals = Float64.(nzval[start_idx:end_idx])
            
            # 2. Reshape to Matrix and wrap row in a Vector to prevent the MethodError
            vals_mat = reshape(vals, 1, length(vals))
            HYPRE.assemble!(A_assembler, [row], cols, vals_mat)
        end
        
        # 3. Both arguments must be Vectors for the RHS as well
        HYPRE.assemble!(b_assembler, [row], [Float64(b_vals[i])])
    end
end

function main(matrix_filename::String)
    # 1. Initialize MPI and the HYPRE runtime
    MPI.Init()
    HYPRE.Init()

    comm = MPI.COMM_WORLD
    myrank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    # 2. Master Rank reads the matrix to prevent OOM
    N = 0
    if myrank == 0
        if endswith(matrix_filename, ".bin")
            A_global = deserialize(matrix_filename)
            A_global = sparse(-A_global)
        else
            A_global = Laplace_2D_9P(parse(Int, matrix_filename))
        end
        N = size(A_global, 1)
    end
    
    # Broadcast the global size to all workers
    N = MPI.bcast(N, 0, comm)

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
    local_nrows = iupper - ilower + 1

    # 4. Initialize parallel HYPRE IJ objects
    A_hypre = HYPREMatrix(comm, ilower, iupper)
    b_hypre = HYPREVector(comm, ilower, iupper)

    A_assembler = HYPRE.start_assemble!(A_hypre)
    b_assembler = HYPRE.start_assemble!(b_hypre)

    # 5. Master-Worker Data Distribution
    if myrank == 0
        # Transpose on Rank 0 for fast row slicing
        At_global = sparse(A_global')
        
        # Free the original global matrix to save RAM
        A_global = nothing 
        GC.gc()
        
        # Distribute slices to all ranks
        for p in 0:(nranks-1)
            # Calculate boundaries for target rank p
            p_ilower = p < rem_rows ? p * (rows_per_rank + 1) + 1 : p * rows_per_rank + rem_rows + 1
            p_iupper = p < rem_rows ? p_ilower + rows_per_rank : p_ilower + rows_per_rank - 1
            
            ptr_start = At_global.colptr[p_ilower]
            ptr_end   = At_global.colptr[p_iupper + 1] - 1
            
            # Extract the raw CSC arrays for this specific chunk
            local_colptr = Vector{Int64}(At_global.colptr[p_ilower : p_iupper + 1] .- (ptr_start - 1))
            local_rowval = Vector{Int64}(At_global.rowval[ptr_start : ptr_end])
            local_nzval  = Vector{Float64}(At_global.nzval[ptr_start : ptr_end])
            local_b      = randn(Float64, length(local_colptr) - 1)
            
            if p == 0
                # Rank 0 processes its own chunk directly
                assemble_local_hypre!(A_assembler, b_assembler, p_ilower, p_iupper, local_colptr, local_rowval, local_nzval, local_b)
            else
                # Send to worker rank
                MPI.Send(length(local_rowval), comm; dest=p, tag=1) # Send array length first
                MPI.Send(local_colptr, comm; dest=p, tag=2)
                MPI.Send(local_rowval, comm; dest=p, tag=3)
                MPI.Send(local_nzval, comm; dest=p, tag=4)
                MPI.Send(local_b, comm; dest=p, tag=5)
            end
        end
        
        # Clear the transposed matrix from Rank 0's memory
        At_global = nothing
        GC.gc()
    else
        # Worker Ranks wait to receive their slices from Rank 0
        nnz = MPI.Recv(Int64, comm; source=0, tag=1)
        
        local_colptr = Vector{Int64}(undef, local_nrows + 1)
        local_rowval = Vector{Int64}(undef, nnz)
        local_nzval  = Vector{Float64}(undef, nnz)
        local_b      = Vector{Float64}(undef, local_nrows)
        
        MPI.Recv!(local_colptr, comm; source=0, tag=2)
        MPI.Recv!(local_rowval, comm; source=0, tag=3)
        MPI.Recv!(local_nzval, comm; source=0, tag=4)
        MPI.Recv!(local_b, comm; source=0, tag=5)
        
        # Assemble received data into HYPRE
        assemble_local_hypre!(A_assembler, b_assembler, ilower, iupper, local_colptr, local_rowval, local_nzval, local_b)
    end

    # Finalize the parallel data structures and sync across network interfaces
    HYPRE.finish_assemble!(A_assembler)
    HYPRE.finish_assemble!(b_assembler)

    # 6. Configure BoomerAMG 
    amg_solver = HYPRE.BoomerAMG(;
        Tol = 0,
        MaxIter = 1,       
        PrintLevel = 0,    
        CoarsenType = 1,       
        InterpType = 0,        
        RelaxType = 0,         
        NumSweeps = 1,         
        StrongThreshold = 0.25 
    )

    # 7. Execute the Safe, Synchronized MPI Benchmark Loop (Replaced BenchmarkTools)
    x_hypre = zero(b_hypre)
    
    # Warmup
    HYPRE_BoomerAMGSetup(amg_solver, A_hypre, b_hypre, x_hypre)

    b = @benchmarkable HYPRE_BoomerAMGSolve($amg_solver, $A_hypre, $b_hypre, $x_hypre)
    t = run(b; evals=1, seconds=300, samples=100)

    if 0 == MPI.Comm_rank(comm)
        show(stdout, "text/plain", t)
        println("\n")
    end
    
    job_id      = get(ENV, "SLURM_JOB_ID", "local") 
    outfilename = "/u/aquerenghi/output_slurm/hypre$job_id.csv"
    matrixname  = occursin(".bin", matrix_filename) ? "NACA$N" : "Laplace_2D_9P$N"
    
    save_trials_result(t, outfilename, matrixname, N, comm)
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
