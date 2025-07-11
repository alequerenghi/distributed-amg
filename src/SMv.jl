function CSR_mul!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}) where {Tv, Ti}
	rows = size(M, 2)
	z    = zero(Tv)
	@inbounds @fastmath for i ∈ 1:rows
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i] = s
	end
	return nothing
end

function residuals!(AMG::AMG_data{Tv, Ti}, l) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	r = AMG.levels[l].r
	CSR_mul!(r, A, x)
	r .= b - r
	return nothing
end


function smooth!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	x  = AMG.levels[l].x
	b  = AMG.levels[l].b
	M  = AMG.levels[l].M
	Md = AMG.levels[l].Md
	y  = AMG.levels[l].xJacobi

	rows = size(M, 2)
	z    = zero(Tv)
	@inbounds @fastmath for _ ∈ 1:n_iter
		for i ∈ 1:rows
			s = z
			for k ∈ nzrange(M, i)
				j = M.rowval[k]
				v = M.nzval[k]
				s += v * x[j]
			end
			y[i] = s + Md[i] * b[i]
		end
		x .= y
	end
	return nothing
end

function correction!(AMG::AMG_data{Tv, Ti}, l) where {Tv, Ti}
	r = AMG.levels[l].r
	P = AMG.levels[l].P
	xₗ₊₁ = AMG.levels[l+1].x
	x = AMG.levels[l].x

	CSR_mul!(r, P, xₗ₊₁)
	x .+= r
	return nothing
end
