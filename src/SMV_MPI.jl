function CSR_mul_MPI!(y::Vector{Tv}, M::SparseMatrixCSC{Tv, Ti}, x::Vector{Tv}, ghosts::Vector{Tv}, layout::DofLayout{Ti}, comm::MPI.Comm) where {Tv, Ti}
	gtl = layout.global_to_local
	ghostᵢ = layout.ghosts_idx
	owner = layout.owner
	myrank = MPI.Comm_rank(comm)
	rows = size(M, 2)
	z = zero(Tv)
	for i ∈ 1:rows
		s = z
		for k ∈ nzrange(M, i)
			j = M.rowval[k]
			v = M.nzval[k]
			if myrank == owner[j]
				s += v * x[gtl[j]]
			else
				s += v * ghosts[ghostᵢ[j]]
			end
		end
		y[i] = s
	end
	return nothing
end

function smooth_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, n_iter::Integer, comm::MPI.Comm) where {Tv, Ti}
	level     = amg.levels[l]
	A         = level.A
	b         = level.b
	x         = level.x
	ghosts    = level.x_ghosts
	layout    = level.layout
	interior  = level.interior
	interface = level.interface
	ghostᵢ  = layout.ghosts_idx
	gtl       = layout.global_to_local
	ltg       = layout.local_to_global
	owner     = layout.owner
	myrank    = MPI.Comm_rank(comm)

	for _ ∈ 1:n_iter

		haloexchange!(x, ghosts, layout, l, comm)
		for i in interior
			diag = zero(Tv)
			s = zero(Tv)
			for k ∈ nzrange(A, i)
				j = A.rowval[k]
				v = A.nzval[k]
				if ltg[i] == j
					diag = v
				else
					s += v * x[gtl[j]]
				end
			end
			x[i] = (b[i] - s) / diag
		end
		haloexchange!(x, ghosts, layout, l, comm)
		for i ∈ interface
			diag = zero(Tv)
			s = zero(Tv)
			for k in nzrange(A, i)
				j = A.rowval[k]
				v = A.nzval[k]
				if ltg[i] == j
					diag = v
				elseif owner[j] == myrank
					s += v * x[gtl[j]]
				else
					s += v * ghosts[ghostᵢ[j]]
				end
			end
			x[i] = (b[i] - s) / diag
		end
	end
	return nothing
end

function haloexchange!(x::Vector{Tv}, ghosts::Vector{Tv}, layout::DofLayout{Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
	gtl = layout.global_to_local
	ghosts_idx = layout.ghosts_idx
	sendmap = layout.sendmap
	recvmap = layout.recvmap
	sendbuf = Dict{Int, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in sendmap)
	recvbuf = Dict{Int, Vector{Tv}}(k => Vector{Tv}(undef, length(v)) for (k, v) in recvmap)

	reqs = MPI.Request[]
	for (k, _) ∈ recvmap
		req = MPI.Irecv!(recvbuf[k], comm; source = k, tag = l)
		push!(reqs, req)
	end
	for (k, v) ∈ sendmap
		buf = sendbuf[k]
		for j in eachindex(v)
			i = gtl[v[j]]
			buf[j] = x[i]
		end
		req = MPI.Isend(buf, comm; dest = k, tag = l)
		push!(reqs, req)
	end
	MPI.Waitall!(reqs)
	for (k, v) in recvmap
		buf = recvbuf[k]
		for i in eachindex(v)
			j = ghosts_idx[v[i]]
			ghosts[j] = buf[i]
		end
	end
	return nothing
end

function residuals_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
	level  = amg.levels[l]
	A      = level.A
	x      = level.x
	b      = level.b
	r      = level.r
	ghosts = level.x_ghosts

	haloexchange!(x, ghosts, level.layout, l, comm)
	CSR_mul_MPI!(r, A, x, ghosts, level.layout, comm)
	r .= b .- r
	return nothing
end

function correction_MPI!(amg::AMG_data_MPI{Tv, Ti}, l, comm::MPI.Comm) where {Tv, Ti}
	level = amg.levels[l]
	r = level.r
	P = level.P
	x = level.x
	xₗ₊₁ = amg.levels[l+1].x
	gₗ₊₁ = amg.levels[l].c_ghosts
	layoutₗ₊₁ = amg.levels[l].layoutᵧ

	# println(l)
	# manca soltanto da capire qui quale livello di layout ha gli indici da scambiare dei ghost.
	haloexchange!(xₗ₊₁, gₗ₊₁, layoutₗ₊₁, l, comm)
	CSR_mul_MPI!(r, P, xₗ₊₁, gₗ₊₁, layoutₗ₊₁, comm)
	x .+= r
	return nothing
end

function restriction!(amg::AMG_data_MPI{Tv, Ti}, l, comm::MPI.Comm) where {Tv, Ti}
	level = amg.levels[l]
	r_ghosts = level.r_ghosts
	r = level.r
	bₗ₊₁ = amg.levels[l+1].b
	Pᵀ = level.Pᵀ
	layout = level.layoutᵣ

	# for i ∈ 0:2
	# 	if i == MPI.Comm_rank(comm)
	# 		println(layout.sendmap)
	# 		show(stdout, "text/plain", Pᵀ)
	# 	end
	# 	MPI.Barrier(comm)
	# end

	haloexchange!(r, r_ghosts, layout, l, comm)
	CSR_mul_MPI!(bₗ₊₁, Pᵀ, r, r_ghosts, layout, comm)
	return nothing
end
