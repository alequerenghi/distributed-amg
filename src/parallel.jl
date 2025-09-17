@everywhere function myrange(N, nchunks, pid)::UnitRange{Int}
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

@everywhere function compute_column_chunk(N::Ti, n::Ti)::Vector{Ti} where {Ti}
    q, r = divrem(N, n)
    return [i <= r ? q + 1 : q for i ∈ 1:n]
end

function compute_col_ranges(colptr::Vector{Int64}, sizes::Vector{Int64})::Vector{Int64}
    prefix = cumsum(sizes)
    N = length(sizes)
    out = Vector{Int64}(undef, N)
    for i ∈ 0:N-1
        lo = (i == 0 ? 0 : prefix[i]) + 1
        hi = prefix[i+1] + 1
        out[i+1] = colptr[hi] - colptr[lo]
    end
    return out
end
