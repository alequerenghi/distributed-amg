using Distributed
@everywhere function smooth_residuals_CSR_distributed(x, b, M, Md, r, A, bₗ₊₁, Pᵀ, n_iter, pid, n_workers)
	x = smooth_distributed(x, b, M, Md, n_iter, pid, n_workers)
	r = residuals_distributed(r, b, A, x, pid, n_workers)
	bₗ₊₁=CSR_mul_distributed(bₗ₊₁, Pᵀ, r, pid, n_workers)
	return (x, r, bₗ₊₁)
end

@everywhere function CSR_mul_distributed(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for i ∈ i1:i2 # can be parallelized
		k_start = M.colptr[i]
		k_end = M.colptr[i+1] - 1
		s = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i] = s
	end
	return y[i1:i2]
end
"Update `y` with respect to `x`"
function CSR_mul_threads!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for i ∈ i1:i2 # can be parallelized
		k_start = M.colptr[i]
		k_end = M.colptr[i+1] - 1
		s = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		y[i] = s
	end
	return nothing
end

@everywhere function residuals_distributed(r::Vector{Tv}, b::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for i ∈ i1:i2
		k_start = M.colptr[i]
		k_end = M.colptr[i+1] - 1
		s = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		r[i] = b[i] - s
	end
	return r[i1:i2]
end
"Compute residuals on vector `r`, return portion of it to work in parallel"
function residuals_threads!(r::Vector{Tv}, b::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for i ∈ i1:i2
		k_start = M.colptr[i]
		k_end = M.colptr[i+1] - 1
		s = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * x[j]
		end
		r[i] = b[i] - s
	end
	return nothing
end

@everywhere function correction_distributed(x::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, xC::Vector{Tv}, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for i ∈ i1:i2
		k_start = M.colptr[i]
		k_end = M.colptr[i+1] - 1
		s = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * xC[j]
		end
		x[i] += s
	end
	return x[i1:i2]
end

"Update `x` based on `AMG.levels[l+1].x`"
function correction_threads!(x::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, xC::Vector{Tv}, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread)
	@inbounds @fastmath for i ∈ i1:i2
		k_start = M.colptr[i]
		k_end = M.colptr[i+1] - 1
		s = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v * xC[j]
		end
		x[i] += s
	end
	return nothing # Just return this portion of x
end

@everywhere function smooth_distributed(x::Vector{Tv}, b::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, Md::Vector{Tv}, n_iter, thread, n_threads) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread) # each processor works alone on a portion of the data
	@inbounds @fastmath for _ ∈ 1:n_iter
		for i ∈ i1:i2
			k_start = M.colptr[i]
			k_end = M.colptr[i+1] - 1
			s = z
			for k ∈ k_start:k_end
				j = M.rowval[k]
				v = M.nzval[k]
				s += v * x[j]
			end
			x[i] = s + Md[i] * b[i]
		end
	end
	return x[i1:i2]
end


"Update `AMG.levels[l].x` on the portion assigned to the respective processor"
function smooth_threads!(AMG::AMG_data{Tv, Ti}, l, n_iter, thread, n_threads) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	M = AMG.levels[l].M
	Md = AMG.levels[l].Md

	rows = size(M, 2)
	z = zero(Tv)
	i1, i2 = vector_chunk_ix(rows, n_threads, thread) # each processor works alone on a portion of the data
	@inbounds @fastmath for _ ∈ 1:n_iter
		for i ∈ i1:i2
			k_start = M.colptr[i]
			k_end = M.colptr[i+1] - 1
			s = z
			for k ∈ k_start:k_end
				j = M.rowval[k]
				v = M.nzval[k]
				s += v * x[j]
			end
			x[i] = s + Md[i] * b[i]
		end
	end
	return nothing # Modify only Amg.levels[l].x, can return it and then data can be put together at the end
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
