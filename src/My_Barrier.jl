module My_Barrier
using Base.Threads, Printf

export ThreadBarrier, wait_threads

struct ThreadBarrier
    count::Int
    current::Atomic{Int}
    phase::Atomic{Int}
    condition::Condition
    condition2::Condition
end

function ThreadBarrier(n::Int)
    return ThreadBarrier(n, Atomic{Int}(0), Atomic{Int}(0), Condition(), Condition())
end

function wait_threads(barrier::ThreadBarrier)
    local_phase = barrier.phase[]
    if atomic_add!(barrier.current, 1) != barrier.count 
        lock(barrier.condition) do
            if barrier.phase[] == local_phase
                @printf("Thread %d, waiting (phase: %d)\n", threadid(), local_phase) # debugging purpose
                wait(barrier.condition)
                @printf("Thread %d, done waiting (phase: %d)\n", threadid(), local_phase) # debugging purpose
            end
        end
    else
        @printf("Thread oltre %d, counter %d/%d (phase: %d)\n", threadid(), barrier.current[], barrier.count, local_phase) # debugging purpose
        barrier.phase[] += 1
        @printf("Thread %d, new phase: %d\n", threadid(), local_phase) # debugging purpose
        atomic_min!(barrier.current, 0)
        @printf("Thread %d, notify all (phase: %d)\n", threadid(), local_phase) # debugging purpose
        notify(barrier.condition, "Value", all=false, error=false)
        @printf("Thread %d, notify all 2 (phase: %d)\n", threadid(), local_phase) # debugging purpose
    end
    
    @printf("Thread %d, critical section ended (phase: %d)\n", threadid(), local_phase) # debugging purpose
end

end
