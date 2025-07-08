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


# CUDA stuff
function max_negative_off_diagonals_in_row_kernel!(
	row_indices::CuDeviceVector{Ti},
	col_indices::CuDeviceVector{Ti},
	values::CuDeviceVector{Tv},
	max_vals::CuDeviceVector{Tv},
	N::Int,
) where {Tv, Ti}
	i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
	if i <= N
		max_val = zero(Tv)
		start_idx = row_indices[i]
		end_idx = row_indices[i+1] - 1
		for k in start_idx:end_idx
			j = col_indices[k]
			v = -values[k]
			if j != i && v > max_val
				max_val = v
			end
		end
		max_vals[i] = max_val
	end
	return nothing
end

function initialize_S_λ_matrices_cuda(A::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, θ::Tv) where {Tv, Ti}
	N = size(A, 1)
	λ = CUDA.zeros(Int, N)
	max_vals = CUDA.zeros(Tv, N)

	# Launch kernel to compute max negative off-diagonal values
	@cuda threads=256 blocks=ceil(Int, N / 256) max_negative_off_diagonals_in_row_kernel!(
		A.rowPtr, A.colVal, A.nzVal, max_vals, N,
	)

	ijv_i = CuArray{Ti}(undef, 0)
	ijv_j = CuArray{Ti}(undef, 0)
	ijv_v = CuArray{Bool}(undef, 0)

	# Populate S and λ on GPU
	@sync begin
		for i in 1:N
			nz = nzr_cuda(A, i) # Replace with appropriate GPU-friendly logic
			threshold = max_vals[i] * θ
			for k in nz
				j = A.rowval[k]
				v = -A.nzval[k]
				if j != i && v > threshold
					append!(ijv_i, i)
					append!(ijv_j, j)
					append!(ijv_v, true)
					atomic_add!(λ[j], 1)
				end
			end
		end
	end

	S = CuSparseMatrixCSC(ijv_i, ijv_j, ijv_v, N, N)
	Sᵀ = transpose(S)
	return S, Sᵀ, λ
end


function update_new_node_cuda!(new_node::Ti, q::Queue{Ti}, λ::CuArray{Int}, node_status::CuArray{Int8},
	A::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, S::CUDA.CUSPARSE.CuSparseMatrixCSC{Bool, Ti}, Sᵀ::CUDA.CUSPARSE.CuSparseMatrixCSC{Bool, Ti}) where {Tv, Ti}

	node_status[new_node] = 1 # C-node

	nzr_ncoupled_to_new_node = nzr_cuda(S, new_node) # Use GPU row access
	for k in nzr_ncoupled_to_new_node
		ncoupled_to_new_node = S.rowval[k]
		if node_status[ncoupled_to_new_node] == 0
			node_status[ncoupled_to_new_node] = 2 # F-node
			if q.is_in_queue[ncoupled_to_new_node]
				dequeue!(q, q.index_in_queue[ncoupled_to_new_node])
			end

			nzr_first_neighbour = nzr_cuda(Sᵀ, ncoupled_to_new_node)
			for k_fnb in nzr_first_neighbour
				second_neighbour = Sᵀ.rowval[k_fnb]
				if node_status[second_neighbour] == 0
					if !q.is_in_queue[second_neighbour]
						enqueue!(q, second_neighbour)
					end
					atomic_add!(λ[second_neighbour], 1)
				end
			end
		end
	end
	return nothing
end

function CF_splitting_cuda(A::CUDA.CUSPARSE.CuSparseMatrixCSC{Tv, Ti}, θ::Tv) where {Tv, Ti}
	N = size(A, 2)
	S, Sᵀ, λ = initialize_S_λ_matrices_cuda(A, θ)

	node_status = CUDA.zeros(Int8, N)
	visited_queue = Queue{Ti}(N)

	first_node = argmax(λ)
	enqueue!(visited_queue, first_node)

	while length(visited_queue) > 0
		max_λ_node = dequeue_max!(visited_queue, λ)
		update_new_node_cuda!(max_λ_node, visited_queue, λ, node_status, A, S, Sᵀ)
	end
	node_status[node_status .== 0] .= 2 # Set remaining nodes as F-nodes

	return node_status
end
