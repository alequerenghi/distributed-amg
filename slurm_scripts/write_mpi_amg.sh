#!/bin/bash

#PARTITION	$1
#MATRIX		$2	
#SAVEDIR	$3
#NNODES		$4
#NTASKS		$5

sbatch <<EOT
#!/bin/bash

#SBATCH --job-name=write-$1_$2_$5
#SBATCH --nodes=$4
#SBATCH --ntasks=$5
#SBATCH --partition=$1
#SBATCH --mem=499G
#SBATCH --time=03:00:00
#SBATCH --output="/u/esteco/querenghia/output_slurm/%x_%j.out"
#SBATCH --error="/u/esteco/querenghia/output_slurm/%x_%j.err"

module purge
module load openMPI/5.0.5

# Prevent UCX from intercepting Julia's internal GC signals (SIGSEGV)
export UCX_ERROR_SIGNALS="SIGILL,SIGBUS,SIGFPE"

# Suppress UCX warnings and memory cache issues on shared filesystems
export UCX_WARN_UNUSED_ENV_VARS=n
export UCX_MEMTYPE_CACHE=no

julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

srun julia --project "/u/esteco/querenghia/distributed-amg/benchmarking/write_amg_MPI.jl" $2 $3


EOT
