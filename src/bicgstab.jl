function dotv(x::Vector{Tv}, y::Vector{Tv}) where {Tv}
	s = zero(Tv)
	@inbounds @fastmath for i ∈ eachindex(x)
		s += x[i]*y[i]
	end
	return s
end

function initialize_x!(AMG)
	for l ∈ 1:AMG.n_levels
		AMG.levels[l].x .= 0
	end
	return nothing
end

function P1!(p, r, v, β, ω, ix_p)
	@inbounds @fastmath for i ∈ ix_p
		p[i] = r[i] + β*(p[i] - ω*v[i])
	end
	return nothing
end

function P2!(h, s, x, p, r, v, α, ix_p)
	@inbounds @fastmath for i ∈ ix_p
		h[i] = x[i] + α * p[i]
		s[i] = r[i] - α * v[i]
	end
	return nothing
end

function P3!(x, r, h, s, xAMG, ω, ix_p)
	@inbounds @fastmath for i ∈ ix_p
		x[i] = h[i] + ω * s[i]
		r[i] = s[i] - ω * xAMG[i]
	end
	return nothing
end

function bicgstab_AMG!(AMG::AMG_data{Tv, Ti}, b::Vector{Tv}, n_iter_BiCGStab, n_smooth_AMG) where {Tv, Ti}

	A    = AMG.levels[1].A
	xAMG = AMG.levels[1].x
	bAMG = AMG.levels[1].b

	# b = MG * b
	bAMG .= b
	xAMG .= 0
	AMG!(AMG, 1, n_smooth_AMG)
	b .= xAMG
	##

	x = rand(length(b))
	ρᵢ₋₁ = α = ω = one(Tv)
	v = copy(b)
	p = copy(b)
	v .= zero(Tv)
	p .= zero(Tv)
	h = copy(b)
	s = copy(b)

	#r  = b - MG * A*x
	CSR_mul!(bAMG, A, x)
	xAMG .= 0
	AMG!(AMG, 1, n_smooth_AMG)
	r = b - xAMG
	##

	t = copy(b)
	r₀ = copy(r)

	ix_v = eachindex(b)
	time0 = time()
	for _ ∈ 1:n_iter_BiCGStab
		ρᵢ = dotv(r₀, r)
		β = ρᵢ*α / (ρᵢ₋₁*ω)
		ρᵢ₋₁ = ρᵢ
		P1!(p, r, v, β, ω, ix_v)

		#v = MG * A*p
		CSR_mul!(bAMG, A, p)
		xAMG .= 0
		AMG!(AMG, 1, n_smooth_AMG)
		v .= xAMG

		α = ρᵢ / dotv(r₀, v)
		P2!(h, s, x, p, r, v, α, ix_v)

		#t = MG * A*s
		CSR_mul!(bAMG, A, s)
		xAMG .= 0
		AMG!(AMG, 1, n_smooth_AMG)
		ω = dotv(xAMG, s) / dotv(xAMG, xAMG)
		P3!(x, r, h, s, xAMG, ω, ix_v)
	end
	time1 = time()

	iter_time = time1 - time0
	return x, iter_time
end

# parallel version, not fully working
function bicgstab_AMG_threads!(AMG::AMG_data{Tv, Ti}, b::Vector{Tv}, n_iter_BiCGStab, n_smooth_AMG) where {Tv, Ti}

	n_threads = nthreads() # mettere ad es n_threads = 1 per misurare speedup

	A    = AMG.levels[1].A
	xAMG = AMG.levels[1].x
	bAMG = AMG.levels[1].b

	vfinished = zeros(Bool, n_threads)

	bAMG .= b
	AMG_A.levels[1].x .= 0 # initialize_x!(AMG)
	@threads for thread ∈ 1:n_threads
		AMG_threads!(AMG, 1, n_smooth_AMG, thread, n_threads, vfinished)
	end
	b .= xAMG

	x = rand(length(b))
	#x .= .5

	ρᵢ₋₁ = α = ω = one(Tv)
	v = copy(b)
	p = copy(b)
	v .= zero(Tv)
	p .= zero(Tv)
	h = copy(b)
	s = copy(b)


	#r  = b-(MG * A)*x
	#CSR_mul_threads!(bAMG, A, x, 1, 1)
	bAMG .= A' * x
	initialize_x!(AMG)
	@threads for thread ∈ 1:n_threads
		AMG_threads!(AMG, 1, n_smooth_AMG, thread, n_threads, vfinished)
	end
	r = b - xAMG

	t = copy(b)
	r₀ = copy(r)

	vfinished = zeros(Bool, n_threads)

	@threads for thread ∈ 1:n_threads

		ix_v = eachindex(b)
		idle_work = 1000
		for iter ∈ 1:n_iter_BiCGStab
			if thread == 1
				ρᵢ = dotv(r₀, r)
				β = ρᵢ*α / (ρᵢ₋₁*ω)
				ρᵢ₋₁ = ρᵢ
				P1!(p, r, v, β, ω, ix_v)
				initialize_x!(AMG)
			end
			sync_threads!(thread, n_threads, vfinished, idle_work)

			#v = (MG * A)*p
			#amg 1 iter su v
			CSR_mul_threads!(bAMG, A, p, thread, n_threads)
			sync_threads!(thread, n_threads, vfinished, idle_work)

			AMG_threads!(AMG, 1, n_smooth_AMG, thread, n_threads, vfinished)

			if thread == 1
				v .= xAMG
				α = ρᵢ / dotv(r₀, v)
				P2!(h, s, x, p, r, v, α, ix_v)
				initialize_x!(AMG)
			end
			sync_threads!(thread, n_threads, vfinished, idle_work)

			#t = (MG * A)*s
			#amg 1 iter su t
			CSR_mul_threads!(bAMG, A, s, thread, n_threads)
			sync_threads!(thread, n_threads, vfinished, idle_work)

			AMG_threads!(AMG, 1, n_smooth_AMG, thread, n_threads, vfinished)

			if thread == 1
				ω = dotv(xAMG, s) / dotv(xAMG, xAMG)
				P3!(x, r, h, s, xAMG, ω, ix_v)
			end
			sync_threads!(thread, n_threads, vfinished, idle_work)

		end
	end

	return x
end
