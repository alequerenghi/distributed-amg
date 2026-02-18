function CSR_mul_MPI!(y::Vector{Tv}, x::Vector{Tv}, layout::DofLayout{Tv, Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
	M_dia = layout.M_local
	M_off = layout.M_ghost
	ghosts = layout.ghosts
	rows = size(M_dia, 2)
	z = zero(Tv)

	reqs = haloexchange!(x, layout, l, comm)

	for i ∈ 1:rows
		s = z
		for k ∈ nzrange(M_dia, i)
			j = M_dia.rowval[k]
			v = M_dia.nzval[k]
			s += v * x[j]
		end
		y[i] = s
	end

	haloupdate!(layout, reqs, comm)

	for i ∈ 1:rows
		s = zero(Tv)
		for k ∈ nzrange(M_off, i)
			j = M_off.rowval[k]
			v = M_off.nzval[k]
			s += v * ghosts[j]
		end
		y[i] += s
	end
	return nothing
end

function smooth_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, n_iter::Integer, comm::MPI.Comm) where {Tv, Ti}
	lvl       = amg.levels[l]
	b         = lvl.b
	x         = lvl.x
	layout    = lvl.layout
	ghosts    = layout.ghosts
	A_diag    = layout.M_local
	A_off     = layout.M_ghost
	interior  = lvl.interior
	interface = lvl.interface
	rows      = A_diag.n

	for _ ∈ 1:n_iter
		for i in interior
			diag = zero(Tv)
			s = zero(Tv)
			for k ∈ nzrange(A_diag, i)
				j = A_diag.rowval[k]
				v = A_diag.nzval[k]
				if i == j
					diag = v
				else
					s += v * x[j]
				end
			end
			x[i] = (b[i] - s) / diag
		end
		reqs = haloexchange!(x, layout, l, comm)
		haloupdate!(layout, reqs, comm)
		for i ∈ interface
			diag = zero(Tv)
			s = zero(Tv)
			for k in nzrange(A_diag, i)
				j = A_diag.rowval[k]
				v = A_diag.nzval[k]
				if i == j
					diag = v
				else
					s += v * x[j]
				end
			end
			for k ∈ nzrange(A_off, i)
				j = A_off.rowval[k]
				v = A_off.nzval[k]
				s += v * ghosts[j]
			end
			x[i] = (b[i] - s) / diag
		end
	end
	return nothing
end

function haloexchange!(x::Vector{Tv}, layout::DofLayout{Tv, Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
	sendmap = layout.sendmap
	sendbuf = layout.sendbufs
	recvbuf = layout.recvbufs

	reqs = MPI.MultiRequest(length(recvbuf) + length(sendbuf))
	rᵢ = 1
	for (k, v) ∈ recvbuf
		MPI.Irecv!(v, comm, reqs[rᵢ]; source = k, tag = l)
		rᵢ += 1
	end
	for (k, v) ∈ sendmap
		buf = sendbuf[k]
		for (i, j) in enumerate(v)
			buf[i] = x[j]
		end
		MPI.Isend(buf, comm, reqs[rᵢ]; dest = k, tag = l)
		rᵢ += 1
	end
	return reqs
end

function haloupdate!(layout::DofLayout{Tv, Ti}, reqs::MPI.MultiRequest, comm::MPI.Comm) where {Tv, Ti}
	recvmap = layout.recvmap
	recvbuf = layout.recvbufs
	ghosts = layout.ghosts
	ghosts_idx = layout.ghosts_idx

	MPI.Waitall(reqs)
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
	level = amg.levels[l]
	x     = level.x
	b     = level.b
	r     = level.r

	CSR_mul_MPI!(r, x, level.layout, l, comm)
	r .= b .- r
	return nothing
end

function correction_MPI!(amg::AMG_data_MPI{Tv, Ti}, l, comm::MPI.Comm) where {Tv, Ti}
	level = amg.levels[l]
	r = level.r
	x = level.x
	xₗ₊₁ = amg.levels[l+1].x
	layoutₗ₊₁ = level.layoutᵧ

	CSR_mul_MPI!(r, xₗ₊₁, layoutₗ₊₁, l, comm)
	x .+= r
	return nothing
end

function restriction!(amg::AMG_data_MPI{Tv, Ti}, l, comm::MPI.Comm) where {Tv, Ti}
	level = amg.levels[l]
	r = level.r
	bₗ₊₁ = amg.levels[l+1].b
	layout = level.layoutᵣ

	CSR_mul_MPI!(bₗ₊₁, r, layout, l, comm)
	return nothing
end
