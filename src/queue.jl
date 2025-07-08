struct Queue{T<:Integer}
         start_end::Vector{Int}
          elements::Vector{T}
    index_in_queue::Vector{Int}
       is_in_queue::Vector{Bool}
    function Queue{T}(N::Integer) where {T<:Integer}
        start_end      = [1;0]
        elements       = zeros(T,    N)
        index_in_queue = zeros(Int,  N)
        is_in_queue    = zeros(Bool, N)
        return new(start_end, elements, index_in_queue, is_in_queue)
    end
end

import Base.length
length(q::Queue{T}) where {T} = q.start_end[2] - q.start_end[1] + 1

function enqueue!(q::Queue{T}, new_element::T) where {T<:Integer}
    @inbounds begin
    q.start_end[2] += 1
    q.elements[q.start_end[2]]    = new_element
    q.index_in_queue[new_element] = q.start_end[2]
    q.is_in_queue[new_element] = true
    end
    return nothing
end

function dequeue!(q::Queue{T}, ix_in_queue::Int) where {T<:Integer}
    @inbounds begin
    first_element           = q.elements[q.start_end[1]]
    element_to_dequeue      = q.elements[ix_in_queue]
    q.elements[ix_in_queue] = first_element
    q.index_in_queue[first_element] = ix_in_queue
    q.start_end[1] += 1
    q.is_in_queue[element_to_dequeue] = false
    end
    return nothing
end

function dequeue_max!(q::Queue{T}, values::Vector{Tv}) where {T, Tv}
    # Find max value in queue
    max_value    = zero(Tv)
    ix_queue_max = 0
    pointer_max  = zero(T)

    @inbounds for ix_queue = q.start_end[1] : q.start_end[2]
        pointer = q.elements[ix_queue]
        value   = values[pointer]
        if value > max_value
            max_value    = value
            ix_queue_max = ix_queue
            pointer_max  = pointer
        end
    end

    # Update q
    if ix_queue_max > 0
        dequeue!(q, ix_queue_max)
    end

    return pointer_max
end
