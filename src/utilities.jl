normalized_residuals(A, x, b) = norm(A' * x - b) / norm(b)
AMG_normalized_residuals(AMG) = normalized_residuals(AMG.levels[1].A, AMG.levels[1].x, AMG.levels[1].b)

function expand_colptr!(colvals::Vector{Ti}, A::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
	N = size(A, 2)
	ptr = 1
	for i in 1:N
		for _ in nzrange(A, i)
			colvals[ptr] = i
			ptr += 1
		end
	end
end

function get_types(AMG::Union{Nothing, SparseMatrixCSC{Tv, Ti}}, comm::MPI.Comm) where {Tv, Ti}
	if 0 == MPI.Comm_rank(comm)
		dtypes = (Tv, Ti)
	else
		dtypes = ()
	end
	Tvv, Tii = MPI.bcast(dtypes, comm)
	return (Tvv, Tii)
end