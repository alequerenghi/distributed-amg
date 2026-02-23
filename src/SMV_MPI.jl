function CSR_mul_MPI!(y::Vector{Tv}, x::Vector{Tv}, layout::DofLayout{Tv, Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
	rows = size(layout.Mₗ, 2)
	Mₗ = layout.Mₗ
	Mₒ = layout.Mₒ
	g = layout.ghosts
	z = zero(Tv)

	reqs = haloexchange!(x, layout, l, comm)

	for i ∈ 1:rows
		s = z
		for k ∈ nzrange(Mₗ, i)
			j = Mₗ.rowval[k]
			v = Mₗ.nzval[k]
			s += v * x[j]
		end
		y[i] = s
	end

	haloupdate!(layout, reqs, comm)

	for i ∈ 1:rows
		s = zero(Tv)
		for k ∈ nzrange(Mₒ, i)
			j = Mₒ.rowval[k]
			v = Mₒ.nzval[k]
			s += v * g[j]
		end
		y[i] += s
	end
	return nothing
end

function smooth_MPI!(amg::AMG_data_MPI{Tv, Ti}, l::Integer, n_iter::Integer, comm::MPI.Comm) where {Tv, Ti}
	level  = amg.levels[l]
	b      = level.b
	x      = level.x
	Md     = level.Md
	n      = level.N_interior
	layout = level.layoutₛ
	g      = layout.ghosts
	Mₗ   = layout.Mₗ
	Mₒ   = layout.Mₒ

	for _ ∈ 1:n_iter
		reqs = haloexchange!(x, layout, l, comm)
		@inbounds for i ∈ 1:n
			s = zero(Tv)
			for k ∈ nzrange(Mₗ, i)
				j = Mₗ.rowval[k]
				v = Mₗ.nzval[k]
				s += v * x[j]
			end
			x[i] = s + Md[i] * b[i]
		end
		haloupdate!(layout, reqs, comm)
		@inbounds for i ∈ (n+1):size(Mₗ, 2)
			diag = zero(Tv)
			s = zero(Tv)
			for k in nzrange(Mₗ, i)
				j = Mₗ.rowval[k]
				v = Mₗ.nzval[k]
				s += v * x[j]
			end
			for k ∈ nzrange(Mₒ, i)
				j = Mₒ.rowval[k]
				v = Mₒ.nzval[k]
				s += v * g[j]
			end
			x[i] = s + Md[i] * b[i]
		end
	end
	return nothing
end

function haloexchange!(x::Vector{Tv}, layout::DofLayout{Tv, Ti}, l::Integer, comm::MPI.Comm) where {Tv, Ti}
	sendmap = layout.sendmap
	sendbuf = layout.sendbufs
	recvbuf = layout.recvbufs

	reqs = MPI.MultiRequest(length(recvbuf) + length(sendbuf))
	iᵣ = 1
	for (k, v) ∈ recvbuf
		MPI.Irecv!(v, comm, reqs[iᵣ], source = k, tag = l)
		iᵣ += 1
	end
	for (k, v) ∈ sendmap
		buf = sendbuf[k]
		for (i, gⱼ) in enumerate(v)
			buf[i] = x[gⱼ]
		end
		MPI.Isend(buf, comm, reqs[iᵣ]; dest = k, tag = l)
		iᵣ += 1
	end
	return reqs
end

function haloupdate!(layout::DofLayout{Tv, Ti}, reqs::MPI.MultiRequest, comm::MPI.Comm) where {Tv, Ti}
	recvmap = layout.recvmap
	recvbuf = layout.recvbufs
	ghosts = layout.ghosts

	MPI.Waitall(reqs)
	for (k, v) in recvmap
		buf = recvbuf[k]
		for i in eachindex(v)
			j = v[i]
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
