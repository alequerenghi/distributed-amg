function thread_idle(n)
    x = 1.0
    for i = 1 : n
        x = cos(x)
    end
    return nothing
end

function all_threads_finished(n_threads, vfinished)
    f = true
    i = 1
    while f && ( i ≤ n_threads )
        if !vfinished[i]
            f = false
        end
        i += 1
    end
    return f
end

function sync_threads!(thread_id, n_threads, vfinished, work)
    if n_threads > 1
        vfinished[thread_id] = true
        if thread_id == 1
            while !all(vfinished) #!all_threads_finished(n_threads, vfinished) 
                thread_idle(work)
            end
            vfinished .= false
        else
            if thread_id ≤ n_threads
                while vfinished[thread_id]
                    thread_idle(work)
                end
            end
        end
    end
    return nothing
end

# Uso
#=
n_threads = nthreads()
vfinished = zeros(Bool, n_threads)

@threads for thread = 1 : n_threads
    some work
    sync_threads!(thread, n_threads, vfinished, 1000)#, cnt)
    other work which needs all threads to have finished their work
end
=#
