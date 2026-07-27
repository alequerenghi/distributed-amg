#!/bin/bash

sbatch <<EOT
#!/bin/bash

#SBATCH --job-name=serial$1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=compute
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --hint=nomultithread
#SBATCH --output=/dev/null
#SBATCH --error=/home/alessandroq/output_slurm/%x_%j.err
#SBATCH --exclude=node[3-4]

export JULIA_CPU_TARGET=znevr3,clone_all

module purge
module load Applications/julia/1.10

julia --project=/home/alessandroq/Documents/distributed-amg -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

julia --project=home/alessandroq/Documents/distributed-amg /home/alessandroq/Documents/distributed-amg/benchmarking/serialbench.jl $1


EOT
