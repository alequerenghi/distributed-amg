#!/bin/bash

sbatch <<EOT
#!/bin/bash

#SBATCH --job-name=hypre$1_$2
#SBATCH --nodes=$3
#SBATCH --ntasks=$2
#SBATCH --partition=compute
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --hint=nomultithread
#SBATCH --output="/home/alessandroq/output_slurm/%x_%j.out"
#SBATCH --error=/home/alessandroq/output_slurm/%x_%j.err
#SBATCH --exclude=node[3-4]

export JULIA_CPU_TARGET=znevr3,clone_all

module purge
module load mpi/mpich-x86_64
module load Applications/julia/1.10

julia --project=/home/alessandroq/Documents/distributed-amg -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

srun julia --project=home/alessandroq/Documents/distributed-amg /home/alessandroq/Documents/distributed-amg/benchmarking/HYPREbench.jl $1
EOT
