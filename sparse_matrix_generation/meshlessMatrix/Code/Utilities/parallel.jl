using Base.Threads

function vector_chunk_ix(N, N_procs, id_proc)
    chunk = trunc(Int, (N+N_procs-1)/N_procs)
    i1    = chunk*id_proc
    i0    = i1-chunk+1
    if i1>N
        i1 = N
    end
    return i0, i1
end

function print_nthreads()
    nt = nthreads()
    if nt == 1
        @printf("%d thread\n", nt)
    else
        @printf("%d threads\n", nt)
    end
end
print_nthreads()
