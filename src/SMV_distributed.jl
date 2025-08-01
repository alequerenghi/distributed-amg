@everywhere function CSR_mul_dumb!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, rowrange::UnitRange{Int}) where {Tv, Ti}
	z = zero(Tv)
	@inbounds @fastmath @threads for i ∈ rowvals(M) # can be parallelized
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			if rowrange.start > j
				continue
			elseif rowrange.stop < j
				break
			end
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i] = s
	end
	return y
end

@everywhere function CSR_mul!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, rowrange::UnitRange{Int}) where {Tv, Ti}
	z = zero(Tv)
	@inbounds @fastmath @threads for i ∈ rowrange # can be parallelized
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i-rowrange.start+1] = s
	end
	return nothing
end


@everywhere function next_b_distributed(r::Vector{Tv}, l, pid) where {Tv}
	Pᵀ = AMG.levels[l].Pᵀ
	rows = size(Pᵀ, 2)
	cols = myrange(rows, nworkers(), pid-1)
	y = Vector{Tv}(undef, length(cols))
	z = zero(Tv)
	@inbounds @fastmath @threads for i ∈ cols # can be parallelized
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

@everywhere function residuals_distributed(x::Vector{Tv}, l, pid) where {Tv}
	A = AMG.levels[l].A
	rows = size(A, 2)
	cols = myrange(rows, nworkers(), pid-1)
	y = Vector{Tv}(undef, length(cols))
	CSR_mul!(y, A, x, cols)
	return y
end

@everywhere function correction_distributed(xₗ₊₁::Vector{Tv}, l, pid) where {Tv}
	P = AMG.levels[l].P
	rows = size(P, 2)
	cols = myrange(rows, nworkers(), pid-1)
	y = Vector{Tv}(undef, length(cols))
	CSR_mul!(y, P, xₗ₊₁, cols)
	return y
end

@everywhere function smooth_distributed(x::Vector{Tv}, l, pid) where {Tv}
	M = AMG.levels[l].M
	rows = size(M, 2)
	i_range = myrange(rows, nworkers(), pid-1) # each processor works alone on a portion of the data
	y = Vector{Tv}(undef, length(i_range))
	CSR_mul!(y, M, x, i_range)
	return y
end