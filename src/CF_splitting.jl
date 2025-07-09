function max_negative_off_diagonals_in_row!(A::SparseMatrixCSC{Tv, Ti}, i::Ti, nz::UnitRange{Ti})::Tv where {Tv, Ti}
	max_aj = zero(Tv)
	for k ∈ nz
		j = A.rowval[k]
		v = -A.nzval[k]
		if j != i && v > max_aj
			max_aj = v
		end
	end
	return max_aj
end
"""
S contains positive entries where A[i, j] > θ  
λ contains number of elements in column j above threshold 
"""
function initialize_S_λ_matrices(A::SparseMatrixCSC{Tv, Ti}, θ::Tv) where {Tv, Ti}
	ijv = ijv_post{Ti, Bool}(1000) # struct with integer indices and random boolean values
	N   = size(A, 1)
	λ  = zeros(Int, N) # count number of elements off diagonal above threshold in column j
	for i ∈ rowrange(A)
		nz = nzr(A, i)
		max_aj = max_negative_off_diagonals_in_row!(A, i, nz)
		threshold = max_aj*θ
		for k ∈ nz
			j = A.rowval[k]
			v = -A.nzval[k]
			if j != i && v > threshold
				push!(ijv, i, j, true) # insert A[i, j] = true
				λ[j] += 1
			end
		end
	end
	f = 1:(ijv.ix_write[1]-1) # range 1:number of elements in ijv
	S = sparse(ijv.i[f], ijv.j[f], ijv.v[f], N, N) # sparse matrix from ijv with boolean entries
	Sᵀ = sparse(ijv.j[f], ijv.i[f], ijv.v[f], N, N)
	return S, Sᵀ, λ
end

"""
Set `new_node` to coarse.  
Update `q`:
- Unprocessed neighbors become fine and are removed from `q`
- Unprocessed second neighbors are added to `q`

λ[second_neighbour] is increased by 1 making it more probable to be extracted
"""
function update_new_node!(new_node::Ti, q::Queue{Ti}, λ::Vector{Int}, node_status::Vector{Int8},
	A::SparseMatrixCSC{Tv, Ti}, S::SparseMatrixCSC{Bool, Ti}, Sᵀ::SparseMatrixCSC{Bool, Ti}) where {Tv, Ti}

	node_status[new_node] = 1 # C-node
	#λ[new_node] = 0 # λ dequeue

	nzr_ncoupled_to_new_node = nzr(S, new_node) # iterate over column j
	@inbounds for k ∈ nzr_ncoupled_to_new_node
		ncoupled_to_new_node = S.rowval[k]
		if node_status[ncoupled_to_new_node] == 0
			node_status[ncoupled_to_new_node] = 2 # F-node
			if q.is_in_queue[ncoupled_to_new_node] # fine node in queue
				ix_in_queue_ncoupled_to_new_node = q.index_in_queue[ncoupled_to_new_node]
				dequeue!(q, ix_in_queue_ncoupled_to_new_node) # remove from queue
			end

			nzr_first_neighbour = nzr(Sᵀ, ncoupled_to_new_node) # first neighbour of n-coupled to new node
			for k_fnb in nzr_first_neighbour
				second_neighbour = Sᵀ.rowval[k_fnb]
				if node_status[second_neighbour] == 0
					if !q.is_in_queue[second_neighbour] #if new node not in queue
						enqueue!(q, second_neighbour) # add to queue
					end
					λ[second_neighbour] += 1
				end
			end
		end
	end
	return nothing
end

#function assign_left_variables!(A::SparseMatrixCSC{Tv,Ti}, node_status, θ) where {Tv, Ti<:Integer}
"Return Vector of fine (2) and coarse (1) nodes"
function CF_splitting(A::SparseMatrixCSC{Tv, Ti}, θ::Tv) where {Tv, Ti}

	N = size(A, 2)
	S, Sᵀ, λ = initialize_S_λ_matrices(A, θ)

	node_status = zeros(Int8, N)
	visited_queue = Queue{Ti}(N)

	first_node = convert(Ti, findmax(λ)[2]) # index of argmax(λ)
	enqueue!(visited_queue, first_node)

	while length(visited_queue) > 0
		max_λ_node = dequeue_max!(visited_queue, λ)
		update_new_node!(max_λ_node, visited_queue, λ, node_status, A, S, Sᵀ)
	end
	node_status[node_status .== 0] .= 2 # all unprocessed become fine

	return node_status
end