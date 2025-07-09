NVTX.@annotate function CSR_mul!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}) where {Tv, Ti}
	rows = size(M, 2)
	z    = zero(Tv)
	s    = z
	@inbounds @fastmath for i ∈ 1:rows
		k_start = M.colptr[i]
		k_end   = M.colptr[i+1] - 1
		s       = z
		for k ∈ k_start:k_end
			j = M.rowval[k]
			v = M.nzval[k]
			s += v*x[j]
		end
		y[i] = s
	end
	return nothing
end

NVTX.@annotate function CSR_mul_th!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}) where {Tv, Ti}
	rows = size(M, 2)
	z = zero(Tv)
	y .= z  # Preallocate y with zeros
	# Calculate chunk size
	chunk_size = ceil(Int, rows / nthreads())
	@inbounds Threads.@threads for t in 1:nthreads()
		start_row = (t - 1) * chunk_size + 1
		end_row = min(t * chunk_size, rows)
		for i in start_row:end_row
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
	end
	return nothing
end

NVTX.@annotate function residuals!(r::Vector{Tv}, b::Vector{Tv}, A::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}) where {Tv, Ti}
	CSR_mul!(r, A, x)
	@inbounds @fastmath for i ∈ eachindex(r)
		r[i] = b[i] - r[i]
	end
	return nothing
end

NVTX.@annotate function residuals_th!(r::Vector{Tv}, b::Vector{Tv}, A::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}) where {Tv, Ti}
	CSR_mul_th!(r, A, x)
	@inbounds @fastmath for i ∈ eachindex(r)
		r[i] = b[i] - r[i]
	end
	return nothing
end




NVTX.@annotate function smooth!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	x  = AMG.levels[l].x
	b  = AMG.levels[l].b
	M  = AMG.levels[l].M
	Md = AMG.levels[l].Md

	rows = size(M, 2)
	z    = zero(Tv)
	@inbounds @fastmath for iter ∈ 1:n_iter
		for i ∈ 1:rows
			k_start = M.colptr[i]
			k_end   = M.colptr[i+1] - 1
			s       = z
			for k ∈ k_start:k_end
				j = M.rowval[k]
				v = M.nzval[k]
				s += v*x[j]
			end
			x[i] = s + Md[i]*b[i]
		end
	end
	return nothing
end

# ALMOST ORIGINAL
NVTX.@annotate function smooth_th!(AMG::AMG_data{Tv, Ti}, l, n_iter) where {Tv, Ti}
	x  = AMG.levels[l].x
	b  = AMG.levels[l].b
	M  = AMG.levels[l].M
	Md = AMG.levels[l].Md

	rows = size(M, 2)
	z = zero(Tv)
	chunk_size = max(1, rows ÷ Threads.nthreads())
	@inbounds @fastmath for iter ∈ 1:n_iter
		tasks = []
		for i_start in 1:chunk_size:rows
			i_end = min(i_start + chunk_size - 1, rows)
			task = Threads.@spawn begin
				for i ∈ i_start:i_end
					k_start = M.colptr[i]
					k_end   = M.colptr[i+1] - 1
					s       = z
					for k ∈ k_start:k_end
						j = M.rowval[k]
						v = M.nzval[k]
						s += v*x[j]
					end
					x[i] = s + Md[i]*b[i]
				end
			end
			push!(tasks, task)
		end
		# Wait for all tasks to complete
		for task in tasks
			wait(task)
		end
	end
	return nothing
end


function smooth_from_A!(AMG::AMG_data{Tv, Ti}, l, n_iter, ω::Tv) where {Tv, Ti}
	x = AMG.levels[l].x
	b = AMG.levels[l].b
	A = AMG.levels[l].A

	rows = size(A, 2)
	z    = zero(Tv)
	ψ   = one(Tv) - ω
	@inbounds @fastmath for iter ∈ 1:n_iter
		for i ∈ 1:rows
			k_start = A.colptr[i]
			k_end = A.colptr[i+1] - 1
			off_diagonal_sum = z
			aᵢᵢ = z
			for k ∈ k_start:k_end
				j = A.rowval[k]
				aᵢⱼ = A.nzval[k]
				if j==i
					aᵢᵢ = aᵢⱼ
				else
					off_diagonal_sum += aᵢⱼ*x[j]
				end
			end
			x[i] = ψ*x[i] + ω * (b[i] - off_diagonal_sum) / aᵢᵢ
		end
	end
	return nothing
end
