# DISTRIBUTED AMG

## 0. Parallelizing Newton smoothing

## 1. Fixing threads

Cleaned all code, removed duplicated functions.

### SMV

Fixing mistakes in `smooth`.

### SMV_threads

Rewritten `smooth_threads` to fix implementation mistake (inverted loop order and avoided memory collision).

### bicgstab

Rewritten for more clarity.

## 2. Distributed version

### SMV_distributed

<!-- (threads) -->

`CSR_mul_distributed` used only to pass to the next level.

`smooth_distributed`, `residuals_distributed` and `correction_distributed` contain the code for the spmv multiplication.

Added function to clean code. Need to pass lots of parameters.

### levels

Functions `smoot_distributed`, `residuals_distributed` and `correction_distributed` are called with `@spawnat` and results are fetched when available.  
Each function sends all necessary parameters to the process performing the execution (this requires serialization of closure and parameters).  
Wrong implementation for `smooth`.

## 3. Last Distributed Attempt

Aded `@everywhere` in order to broadcast `AMG_data` and `AMG_level`

Distributed is supposed to work using Docker-compose. We create a Docker container which acts as master and other containers working as workers.  
The nodes communicate using TCP (HTTPS to login) and each can contact any other.  
The master sends tasks to workers and they return the results.

First attempt to simulate a distributed environment.

### parallel

`myrange` to divide workload among processes-

### SMV_distributed

`CSR_mul_distributed` works on range of columns instead of computing it.  
Work on a reduced size output vector.

Added function to compute passage to next layer.

Reduced parameters required to pass to functions (like in `residuals_distributed`)

### levels

`copy_portions!` copies the results of distributed operations.

Now use `remotecall_fetch` instead of `@spawnat` and `fetch`. No longer sending all data, only `x`, `b`, `r`... things that change.  
After each operation copy the results from each individual vector to the results one.

### main_distributed

Now send everywhere `AMG_data` with `@everywhere` and interpolation.

## 4. My First MPI Program

Discovered about MPI. Trying to use it with Distributed.

Looking at the docs on (juliaparallel.org)[https://juliaparallel.org/MPI.jl/stable/].

### SMV_MPI

`CSR_mul_MPI` performed on rows. Output combined using `MPI.Reduce`.

Methods take no parameters... weird.

### levels

Pass a `MPIWorkerManager` which does MPI tasks.

### main_MPI

Everything is defined at root level. `addprocs(MPIWorkerManager())` adds new workers.  
Use `start_main_loop` to prevent other workers from running.  
Doesn't work too well.

## 5. bcast AMG_data

Watched Julia 2024 workshop on HPC. Better understanding of MPI and how it works.

No longer using Docker as test environment. With MPI we can simulate a distributed environment in the local machine. Also gained access to cineca infrastructure.

Use `MPI.bcast` to send `AMG_data` once and then perform operations by sending `x` only.

### SMV_MPI

Spmv multiplication performed along columns now, no longer on rows.  
`CSR_mul_MPI!` broadcasts `x` and reduce results with `MPI.Reduce!` and `+` opeartor. Initialize `y` with 0s on all ranks because each rank works on a portion of `y` only.

### levels

No longer using `@mpi_do`. Better understanding of how MPI works.

### main_MPI

No longer using MPIClusterManagers.

Create `AMG_data` in root and broadcast with `MPI.bcast`.  
Broken main into `init` and `iterations!` phases.

## 6. Scatter A each time

Since `MPI.bcast` can olny send small matrices, now implementing new way to perform distributed operations.  
Each matrix is scattered each time we perform spmv multiplication.

### utilities

Expand the compacted colptr vector so that `S[I[k], J[k]] = V[k]` and `sparse` can be used.

### parallel

Compute the span range for rows and non-zeros for each column chunk

### SMV_MPI

`CSR_mul_MPI!` scatters each time the matrix `A`:

- divide `colptr` into chunks and compute the span of each chunk
- expand `colptr`
- scatter `colptr`, `rowval` and `nzval`
- reconstruct with `sparse`
- perform spmv multiplication

Collects data using `MPI.Reduce!` and `+`.

### levels

`AMG` now known only on root level. No longer know how many levels there are, need to broadcast the level for other ranks.  
broadcast `A` and sizes of matrices, then perform operations as usual.

## 7. Precomputation

## SMV_MPI

Another version of `CSR_mul_MPI!` where only `nzval` is scattered, used by `smooth_MPI!` and `residuals_MPI!`.  
Sizes of matrix are passed so it is not necessary to send it each time.

`prepare_next!` manages the passage to next level.

`precompute_colval_rowval` distributes `rowvals`, `colvals` and sizes to reduce transfer operations.

## 8. Scatter AMG_level

### SMV_MPI

No need to pass additional parameters to `CSR_mul_MPI!`. Now each rank already has the full matrix.  
Collects output using `Gatherv!` and `MPI.IN_PLACE`.

No need to pass additional parameters (`rowvals`, `colvals` and `size_receiving`). `correction_MPI!`, `residuals_MPI!` and `smooth_MPI!` use preallocated matrices in `levels`.

No need to precompute rowval and colval.

### levels

Broadcast only `A` and `P` and construct a new `AMG_level` using constructor (recomputes `M`, `Md` and `PT` on each rank).

Better parametrization of broadcasted matrices.

`AMG_MPI!` uses levels broadcasted previously.

### main_MPI

Removed `init` and initialize in root. Pass `AMG_data` or `Nothing` to `iterations_MPI`.

Broadcasts matrices to reconstruct each level and push a new `AMG_level` into `levels`.

### utilities

Can obtain datatypes from parametric struct.

### benchmarking

Tested `MPI.Reduce` with `MPI.SUM` vs. `MPI.Gather` for `CSR_mul_MPI`. Gather is better as it doesn't require to allocate big vectors.  
Tested halo vs broadcast. Halo performs better

Tested broadcast (`MPI.bcast`) vs scatter-broadcast (send each vector with `MPI.Bcast!`). `bcast` infeasible for bigger matrices.  
Tested scatter-broadcasat vs scatter: scatter is too complicated and looks ugly with `sparse`.  
Testing serial vs. MPI. MPI should be better.

### small_script

Testing new method works with `CSR_mul_MPI!`.

## 9. Last Phase

Initialize AMG, then start dividing matrices using this struct

```julia
struct AMG_level_MPI{Tv, Ti}
    A::SparseMatrixCSC{Tv, Ti}
    P::SparseMatrixCSC{Tv, Ti}
    PT::SparseMatrixCSC{Tv, Ti}
    M::SparseMatrixCSC{Tv, Ti}
    Md::Vector{Tv}
    x::Vector{Tv}
    r::Vector{Tv}
    xJacobi::Vector{Tv}
    b::Vector{Tv}
end
```

Each MPI rank contains a slice of the matrix divided by column chunks.  
This is used instead of `AMG_data` to perform the operations. For multiplications, the multiplicand is broadcasted with `MPI.Bcast!` while the results is gathered with `MPI.Gather!`.  
In this way matrices are shared once and only the relevant portions of each.

Now functions have better signatures with hints to parameters types.

### parallel

`compute_col_ranges` correctly returns the first and last index (in `rowval` and `nzval`) for each chunk.

### SMV_MPI

`CSR_mul_MPI` retrieves origianl output length (should be known already!!!) and collects outputs with `Gather!`.  
No need to use `enumerate` use simply `1:size(A, 2)` (could be `axes(A, 2)`).

### levels

Now scattering `A`, `P`, `PT` and `M`. New struct allows to scatter only sensible data, not the whole matrix on each rank.

Scattering a matrix requires to know the sizes of the original matrix, then then perform a non-blocking send of the `colptr` vector. Each rank gets their portion (known by `myrange` +1).  
The other vectors are scattered via `Scatterv!`. Sizes are known by `compute_col_ranges` on root and by scattering this info.  
Use the constructor `SparseMatrixCSC` to construct local matrices (`colptr` is subtracted by their minimum +1).

### main_MPI

Now pass amg (either `AMG_data` or `Nothing`) to `iterations`.  
Then in `iterations` generate a `AMG_level_MPI` for each level and push it into a vector. The initial constant term and solution vector are updated in the root. The smoothing vector `Md` is copied to the struct.

### benchmarking

### General Changes

Modified main to accept external parameter

# On the parallelization of multi-grid methods using a non-overlapping domain decomposition data structure

Partial faliure

- Missing non-overlapping domain decomposition, maybe introduced in next iteration

Implemented

- Gauss-Seidel type smoother with lagging ghost values

Now operations require exchanges only of ghost values for domains that overlap.

ONLY 1D

## Algorithm

1. Divide matrices into chunks
2. Define ownership of points individually. Ownership is based on rank and matrix (either A, P or P').
3. All operations involve exchange of values owned by other ranks
   - Smoothing uses a lagging method: first perform computations for values that don't depend on other ranks, then update ghosts and compute the remaining values
   - First exchange ghosts with neighbors and then perform spmv multiplication
   - At coarse level aggregate info, perform lu solve and distribute solutions

## Data Structures

```julia
struct DofLayout{Ti}
	ghosts_idx      :: Dict{Ti, Ti}             # mapping of global index into ghost vector
	recvmap         :: Dict{Int, Vector{Ti}}    # rank -> DOFs owned by rank (global)
	sendmap         :: Dict{Int, Vector{Ti}}    # rank -> DOFs to send to rank (global, requires communication to build)
	local_to_global :: Vector{Ti}
	global_to_local :: Dict{Ti, Ti}
	owner           :: Vector{Int}
end
```

```julia
struct AMG_level_MPI{Tv, Ti}
	A           :: SparseMatrixCSC{Tv, Ti}
	P           :: SparseMatrixCSC{Tv, Ti}
	Pᵀ          :: SparseMatrixCSC{Tv, Ti}
	x           :: Vector{Tv}
	b           :: Vector{Tv}
	r           :: Vector{Tv}
	x_ghosts    :: Vector{Tv}               # ghosts for A
	r_ghosts    :: Vector{Tv}               # ghosts for restriction  P'
	c_ghosts    :: Vector{Tv}               # ghosts for recombination P
	interior    :: Vector{Ti}               # DOFs that have only local dependencies.
	interface   :: Vector{Ti}               # DOFs that depend on neighbors
	layout      :: DofLayout{Ti}            # ownership information for A
	layoutᵣ     :: DofLayout{Ti}            # ownership information for P'
	layoutᵧ     :: DofLayout{Ti}            # ownership information for P
end
```

This should work correctly but now should move to 2D problems.

## METIS

Partitioning of the domain is performed with Metis Graph partitioning.

# Parallelization of Multi-Grid Methods using a Non-Overlapping Domain Decomposition Data Structure

## DONE

- parallel GS for smoothing
- data structure to hold distributed AMG level
- distributed AMG code

## TODO

- reduce communication in GS
- define ordering to improve efficiency
- use METIS to partition each domain effectively
- hypre implementation of GS to increase efficiency
