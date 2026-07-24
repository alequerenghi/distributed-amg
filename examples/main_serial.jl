using Serialization
include("../AMG.jl")

function main(matrixfile::String; N_points = 2000, N_AMG_iter = 22, ω = 1.0, θ = 0.2)
	# test 9 point FD laplacian matrix = -∇² on 500x500 2D grid
  if endswith(matrixfile, ".bin")
      A = deserialize("csc_41049.bin") #Laplace_2D_9P(N) Laplace_2D_9P(N_points)# A = sparseMatrixForAMG
      A = sparse(-A')
  else
      A = Laplace_2D_9P(parse(Int, matrixfile))
  end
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

	amg = AMG_initialize(A, θ, ω)
    println(typeof(amg))
    println("Size: $(round(Base.summarysize(amg) / 2^30, sigdigits=4)) GB")
    println("Size of M: $(sum([Base.summarysize(amg.levels[i].A) for i ∈ 1:amg.n_levels]) / 2^20)")
    println("Mathematical nnz:", nnz(amg.levels[3].A))
    println("Allocated capacity:", length(amg.levels[3].A.nzval))
	# Random solution
	amg.levels[1].b .= A' * randn(A.m)
	amg.levels[1].x .= 0 # <= initial guess  1.this is the result that have to be returned

  i = compute_iterations_required_for_solve(amg, 1)

  println(i)
  # b = @benchmark iterations($amg, 1, 1) evals=1 seconds=300 samples=100
	# show(stdout, "text/plain", b)
	# println("\n")
	# println("Final residual: $(norm(A' * amg.levels[1].x - b0) /  norm(b0))")
end

function iterations(amg::AMG_data{Tv, Ti}, n_smooth, N_AMG_iter) where {Tv, Ti}
	for _ in 1:N_AMG_iter
		AMG!(amg, 1, n_smooth)
	end
end

function compute_iterations_required_for_solve(amg::AMG_data{Tv, Ti}, n_smooth::Integer, prec=1e-8) where {Tv, Ti}
    b0 = copy(amg.levels[1].b)
    CSR_mul!(amg.levels[1].r, amg.levels[1].A, amg.levels[1].x)
    nb0 = norm(b0)
    r0 = norm(amg.levels[1].r .- b0) / nb0
    iter = 0
    while r0 > prec
        AMG!(amg, 1, n_smooth)
        CSR_mul!(amg.levels[1].r, amg.levels[1].A, amg.levels[1].x)
        r0 = norm(amg.levels[1].r .- b0)  / nb0
        iter += 1
        println("Iteration $iter residual: $(r0)")
    end
    return iter
end
# main()
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
