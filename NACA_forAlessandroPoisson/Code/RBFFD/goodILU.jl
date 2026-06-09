getILURatio(A, iluA) = ( nnz(iluA.L) + nnz(iluA.U) ) / nnz(A)

function goodILUstep(A, targetRatio, tau)
    iluA = ilu(A, τ=tau)
    ratio = getILURatio(A, iluA)
    tauMultiplier = ratio / targetRatio
    relativeDifference = abs( (ratio - targetRatio) / targetRatio )
#    @printf("  tau = %.2f, ratio = %.2f\n", tau, ratio)
    return iluA, ratio, tauMultiplier, relativeDifference
end

function getGoodILU(A, targetRatio, tau)
#    print("ILU: ")
    relativeTolerance = 0.3
    iluA, ratio, tauMultiplier, relativeDifference = goodILUstep(A, targetRatio, tau)
    while relativeDifference > relativeTolerance
        tau *= tauMultiplier
        oldRatio = ratio
        iluA, ratio, tauMultiplier, relativeDifference = goodILUstep(A, targetRatio, tau)
        correctTauIncrease = ( tauMultiplier > 1 ) & ( ratio < oldRatio )
        correctTauDecrease = ( tauMultiplier < 1 ) & ( ratio > oldRatio )
        correctDirection = correctTauIncrease | correctTauDecrease
        if !correctDirection
            relativeDifference = 0.0
        end
    end
    return iluA, ratio, tau
end
