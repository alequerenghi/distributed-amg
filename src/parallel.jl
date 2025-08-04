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

@everywhere function split_count(N::Ti, n::Ti)::Vector{Ti} where {Ti}
    q, r = divrem(N, n)
    return [i <= r ? q + 1 : q for i ∈ 1:n]
end
