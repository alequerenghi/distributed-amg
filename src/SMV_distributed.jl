@everywhere function CSR_mul!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, rowrange::UnitRange{Int}) where {Tv, Ti}
	z = zero(Tv)
	@inbounds @fastmath for i ∈ rowrange # can be parallelized
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i-rowrange.start+1] = s
	end
	return y
end


@everywhere function next_b_distributed(r::Vector{Tv}, l, pid) where {Tv}
	Pᵀ = AMG.levels[l].Pᵀ
	rows = size(Pᵀ, 2)
	cols = myrange(rows, nworkers(), pid-1)
	y = Vector{Tv}(undef, length(cols))
	z = zero(Tv)
	@inbounds @fastmath for i ∈ cols # can be parallelized
		s = z
		for k ∈ nzrange(Pᵀ, i)
			j = Pᵀ.rowval[k]
			v = Pᵀ.nzval[k]
			s += v * r[j]
		end
		y[i-cols.start+1] = s
	end
	return y
end

@everywhere function residuals_distributed(x::Vector{Tv}, b::Vector{Tv}, l, pid) where {Tv}
	A = AMG.levels[l].A
	rows = size(A, 2)
	z = zero(Tv)
	cols = myrange(rows, nworkers(), pid-1)
	y = Vector{Tv}(undef, length(cols))
	@inbounds @fastmath for i ∈ cols
		s = z
		for k ∈ nzrange(A, i)
			j = A.rowval[k]
			v = A.nzval[k]
			s += v * x[j]
		end
		y[i-cols.start+1] = b[i]-s
	end
	return y
end

@everywhere function correction_distributed(x::Vector{Tv}, xₗ₊₁::Vector{Tv}, l, pid) where {Tv}
	P = AMG.levels[l].P
	rows = size(P, 2)
	cols = myrange(rows, nworkers(), pid-1)
	y = Vector{Tv}(undef, length(cols))
	z = zero(Tv)
	@inbounds @fastmath for i ∈ cols
		s = z
		for k ∈ nzrange(P, i)
			j = P.rowval[k]
			v = P.nzval[k]
			s += v * xₗ₊₁[j]
		end
		y[i-cols.start+1] = s + x[i]
	end
	return y
end

@everywhere function smooth_distributed(x::Vector{Tv}, b::Vector{Tv}, l, pid) where {Tv}
	M = AMG.levels[l].M
	Md = AMG.levels[l].Md
	rows = size(M, 2)
	i_range = myrange(rows, nworkers(), pid-1) # each processor works alone on a portion of the data
	y = Vector{Tv}(undef, length(i_range))
	z = zero(Tv)
	for i ∈ i_range
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i-i_range.start+1] = s + Md[i] * b[i]
	end
	return y
end