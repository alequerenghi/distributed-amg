#!/bin/bash

#PARTITION	$1
#MATRIX		$2
sbatch <<EOT
#!/bin/bash

#SBATCH --job-name=serial-$1_$2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=$1
#SBATCH --mem=499G
#SBATCH --time=03:00:00
#SBATCH --output="/u/esteco/querenghia/output_slurm/%x_%j.out"
#SBATCH --error="/u/esteco/querenghia/output_slurm/%x_%j.err"

julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

julia --project "/u/esteco/querenghia/distributed-amg/benchmarking/serialbench.jl" $2


EOT
