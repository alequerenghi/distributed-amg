function smooth_MPI!(levels::Vector{AMG_level_MPI{Tv, Ti}}, l::Int, n_iter::Int, comm::MPI.Comm) where {Tv, Ti}
	x = levels[l].x
	b = levels[l].b
	M = levels[l].M
	Md = levels[l].Md
	y = levels[l].xJacobi

	@inbounds for _ ∈ 1:n_iter
		CSR_mul_MPI!(y, M, x, comm)
		x .= y .+ Md .* b
	end
	return nothing
end

function CSR_mul_MPI!(y::Vector{Tv}, A::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, comm::MPI.Comm) where {Tv, Ti}
	A.m == length(x) || throw("length of input vector x, $(length(x)) != number of rows, $(A.m)")
	comm_rank = MPI.Comm_rank(comm)
	comm_size = MPI.Comm_size(comm)
	root      = 0

	MPI.Bcast!(x, comm)

	y_local = Vector{Tv}(undef, size(A, 2))

	z = zero(Tv)
	for i ∈ 1:size(A, 2)
		s = z
		for k in nzrange(A, i)
			j = A.rowval[k]
			v = A.nzval[k]
			s += v * x[j]
		end
		y_local[i] = s
	end
	N = MPI.Reduce(A.n, MPI.SUM, comm)
	if root == comm_rank
		N == length(y) || throw("length of output array y, $(length(y)) != number of columns, $N")
		sizes = compute_column_chunk(N, comm_size)
		y_sendbuf = VBuffer(y, sizes)
	else
		y_sendbuf = VBuffer(nothing)
	end
	MPI.Gatherv!(y_local, y_sendbuf, comm)
	return nothing
end

function residuals_MPI!(levels::Vector{AMG_level_MPI{Tv, Ti}}, l::Int, comm::MPI.Comm) where {Tv, Ti}
	A = levels[l].A
	x = levels[l].x
	b = levels[l].b
	r = levels[l].r

	CSR_mul_MPI!(r, A, x, comm)
	r .= b .- r
	return nothing
end

function correction_MPI!(levels::Vector{AMG_level_MPI{Tv, Ti}}, l::Int, comm::MPI.Comm) where {Tv, Ti}
	r = levels[l].r
	P = levels[l].P
	xₗ₊₁ = levels[l+1].x
	x = levels[l].x

	CSR_mul_MPI!(r, P, xₗ₊₁, comm)
	x .+= r
	return nothing
end