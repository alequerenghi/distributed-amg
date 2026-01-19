using SparseArrays

function Laplace_1D(N)
	aP = 2*ones(N) # i
	aE = -ones(N) # i+1
	aW = -ones(N) # i-1
	aE[N] = 0
	aW[1] = 0
	A = spdiagm(-1 => aW[2:end], 0 => aP[:], 1 => aE[1:(end-1)])
	return A
end
