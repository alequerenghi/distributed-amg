#!/bin/bash

#PARTITION	$1
#MATRIXDIR	$2	
#NNODES		$3
#NTASKS		$4

sbatch <<EOT
#!/bin/bash

#SBATCH --job-name=mpi-$1_$4
#SBATCH --nodes=$3
#SBATCH --ntasks=$4
#SBATCH --partition=$1
#SBATCH --mem=499G
#SBATCH --time=30
#SBATCH --output="$HOME/output_slurm/%x_%j.out"
#SBATCH --error="$HOME/output_slurm/%x_%j.err"

module purge
module load openMPI/5.0.5

# Prevent UCX from intercepting Julia's internal GC signals (SIGSEGV)
export UCX_ERROR_SIGNALS="SIGILL,SIGBUS,SIGFPE"

# Suppress UCX warnings and memory cache issues on shared filesystems
export UCX_WARN_UNUSED_ENV_VARS=n
export UCX_MEMTYPE_CACHE=no

julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

srun julia --project /u/esteco/querenghia/distributed-amg/benchmarking/MPIbench.jl $2


EOT
