mutable struct PreconditionedSolverData
    Pl              # ILU factorization, for example
    min_iterations  # iterations after updating preconditioner
    last_iterations # iterations taken at each timestep
    diff_iterations # cumulated last_iterations-min_iterations
    factorize       # boolean
    ratio           # ratio between nnz(L)+nnz(U) and nnz(starting matrix)
    reltol          # relative tolerance for the solver
    function PreconditionedSolverData(; reltol=1e-8)
        Pl              = []
        min_iterations  = 0
        last_iterations = 1
        diff_iterations = 0
        factorize       = true
        ratio           = 1
        new(Pl, min_iterations, last_iterations, diff_iterations, factorize, ratio, reltol)
    end
end

function update_factorize!(psd::PreconditionedSolverData, λ)
    single_iteration = psd.last_iterations >     λ     * psd.min_iterations # quando le iterazioni sono λ volte il minimo
    cumulated        = psd.diff_iterations > (19*λ-18) * psd.min_iterations # quando la differenza cumulata è 20 volta il minimo (per λ=2)
    psd.factorize    = single_iteration || cumulated
    return nothing
end

function update_iterations!(psd::PreconditionedSolverData, last_iterations)
    psd.last_iterations  = last_iterations
    psd.diff_iterations += last_iterations - psd.min_iterations
    if psd.factorize
        psd.min_iterations  = last_iterations
        psd.diff_iterations = 0
    end
    return nothing
end
