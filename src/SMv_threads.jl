
"Update `y` with respect to `x`"
function CSR_mul_threads!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	@threads for thread ∈ 1:n_threads
		i_range = myrange(rows, n_threads, thread)
		@inbounds @fastmath for i ∈ i_range

			s = z
			for k ∈ nzrange(M, i)
				j = M.rowval[k]
				v = M.nzval[k]
				s += v * x[j]
			end
			y[i] = s
		end
	end
	return nothing
end


"Compute residuals on vector `r`, return portion of it to work in parallel"
function residuals_threads!(AMG::AMG_data{Tv, Ti}, l, n_threads) where {Tv, Ti}
	A = AMG.levels[l].A
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	r = AMG.levels[l].r
	CSR_mul_threads!(r, A, x, n_threads)
	r .= b - r
	return nothing
end



"Update `x` based on `AMG.levels[l+1].x`"
function correction_threads!(AMG::AMG_data{Tv, Ti}, l, n_threads) where {Tv, Ti}
	r = AMG.levels[l].r
	P = AMG.levels[l].P
	xₗ₊₁ = AMG.levels[l+1].x
	x = AMG.levels[l].x
	CSR_mul_threads!(r, P, xₗ₊₁, n_threads)
	x .+= r
	return nothing # Just return this portion of x
end




"Update `AMG.levels[l].x` on the portion assigned to the respective processor"
function smooth_threads!(AMG::AMG_data{Tv, Ti}, l, thread, n_threads) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	M = AMG.levels[l].M
	Md = AMG.levels[l].Md
	y = AMG.levels[l].xJacobi

	rows = size(M, 2)
	z = zero(Tv)
	i_range = myrange(rows, n_threads, thread) # each processor works alone on a portion of the data
	@inbounds @fastmath for i ∈ i_range
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i] = s + Md[i] * b[i]
	end
	return nothing
end

#=
function Jacobi_threads!(x_out::Vector{Tv}, AMG::AMG_data{Tv, Ti}, x_in::Vector{Tv}, l, n_iter, thread, n_threads) where {Tv,Ti}
	#x  = AMG.levels[l].x
	b  = AMG.levels[l].b
	M  = AMG.levels[l].M
	Md = AMG.levels[l].Md
	#r  = AMG.levels[l].r

	rows = size(M, 2)
	z    = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for iter = 1 : n_iter
		for i = i1 : i2
			k_start = M.colptr[i]
			k_end   = M.colptr[i+1] - 1
			s = z
			for k = k_start : k_end
				j = M.rowval[k]
				v = M.nzval[k]
				s += v*x_in[j]
			end
			x_out[i] = s + Md[i]*b[i]
		end
	end
	return nothing
end
=#
