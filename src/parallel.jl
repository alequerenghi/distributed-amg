function myrange(N, nchunks, pid)::UnitRange{Int}
	q, r = divrem(N, nchunks)
	if pid <= r
		first = (q + 1) * (pid - 1) + 1
		last = first + q
	else
		first = (q + 1) * (r) + q * (pid - 1 - r) + 1
		last = first + q - 1
	end
	return first:last
end

function compute_column_chunk(N::Ti, n::Ti)::Vector{Ti} where {Ti}
	q, r = divrem(N, n)
	return [i <= r ? q + 1 : q for i ∈ 1:n]
end

function compute_col_ranges(colptr::Vector{Ti}, n::Integer)::Vector{Ti} where {Ti}
	q, r = divrem(length(colptr)-1, n)
	out = Vector{Int64}(undef, n)
	for i ∈ 1:n
		if i ≤ r
			lo = (q + 1) * (i - 1) + 1
			hi = lo + q
		else
			lo = (q + 1) * r + q * (i - r - 1) + 1
			hi = lo + q - 1
		end
		out[i] = colptr[hi+1] - colptr[lo]
	end
	return out
end
