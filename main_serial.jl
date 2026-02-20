include("AMG.jl")

function main(; N_points = 10000, N_AMG_iter = 22, ω = 1.0, θ = 0.2)
	# test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
	A = Laplace_2D_5P(N_points)# A = sparseMatrixForAMG
	# To use RBF-FD discretization of -∇²
	# minus sign because A must be positive definite, transpose because it must be stored by rows
	#A = sparse(-∇²')

	# strong connections threshold
	# θ = 0.2

	# over relaxation factor for Gauss-Seidel smoothing
	# ω = 1.0 #1.35

	# Setup AMG
	# interpolation_flag:
	# 1 : direct interpolation
	# 2 : standard interpolation

	amg = AMG_initialize(A, θ, ω, interpolation_flag = 2, n_levels = 5)
	# Random solution
	amg.levels[1].b .= A' * randn(A.m)
	amg.levels[1].x .= 0 # <= initial guess  1.this is the result that have to be returned

	b0 = copy(amg.levels[1].b)
	b = @benchmark iterations($amg, $1, $N_AMG_iter) evals=1 seconds=300 samples=100
	show(stdout, "text/plain", b)
	println("\n")
	# println("Final residual: $(norm(A' * amg.levels[1].x - b0) /  norm(b0))")
end

function iterations(amg::AMG_data{Tv, Ti}, n_smooth, N_AMG_iter) where {Tv, Ti}
	for _ in 1:N_AMG_iter
		AMG!(amg, 1, n_smooth)
	end
end

# main()
if abspath(PROGRAM_FILE) == @__FILE__
	main(N_points = parse(Int64, ARGS[1]))
end
