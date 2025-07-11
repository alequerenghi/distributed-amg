function partial_results_and_residuals!(h, s, x, p, α, r, v)
	for i ∈ 1:length(x)
		h[i] = x[i] + p[i] * α
		s[i] = r[i] - v[i] * α
	end
	return nothing
end

function partial_results_and_residuals_threads!(h::Vector{Tv}, s::Vector{Tv}, x::Vector{Tv}, p::Vector{Tv}, α, r::Vector{Tv}, v::Vector{Tv}, n_workers) where {Tv}
	@threads for i ∈ 1:length(x)
		h[i] = x[i] + p[i] * α
		s[i] = r[i] - v[i] * α
	end
	return nothing
end

function results_and_residuals!(x, r, h, s, ω, AMG_out)
	for i ∈ 1:length(x)
		x[i] = h[i] + s[i] * ω
		r[i] = s[i] - AMG_out[i] * ω
	end
	return nothing
end

function results_and_residuals_threads!(x, r, h, s, ω, AMG_out, n_threads)
	@threads for i ∈ 1:length(x)
		x[i] = h[i] + s[i] * ω
		r[i] = s[i] - AMG_out[i] * ω
	end
	return nothing
end

function next_iteration_values!(p, r, v, ω, β)
	for i ∈ 1:length(p)
		p[i] = r[i] + (p[i] - v[i] * ω) * β
	end
	return nothing
end

function next_iteration_values_threads!(p, r, v, ω, β, n_workers)
	@threads for i ∈ 1:length(p)
		p[i] = r[i] + (p[i] - v[i] * ω) * β
	end
	return nothing
end



function precond_AMG!(AMG::AMG_data{Tv, Ti}, x::Vector{Tv}, n_smooth_AMG) where {Tv, Ti}
	b = AMG.levels[1].b
	A = AMG.levels[1].A
	CSR_mul!(b, A, x)
	AMG.levels[1].x .= zero(Tv)
	AMG!(AMG, 1, n_smooth_AMG)
end


function precond_AMG_threads!(AMG::AMG_data{Tv, Ti}, x::AbstractVector{Tv}, n_smooth_AMG, n_threads) where {Tv, Ti}
	b = AMG.levels[1].b
	A = AMG.levels[1].A
	CSR_mul!(b, A, x)
	AMG.levels[1].x .= zero(Tv)
	AMG_threads!(AMG, 1, n_smooth_AMG, n_threads)
end


function bicgstab_AMG!(AMG::AMG_data{Tv, Ti}, b::Vector{Tv}, n_iter_BiCGStab, n_smooth_AMG, tol::Tv) where {Tv, Ti}

	AMG_out = AMG.levels[1].x

	# Apply preconditioning to vector b
	AMG.levels[1].b .= b
	AMG_out .= 0
	AMG!(AMG, 1, n_smooth_AMG)
	b .= AMG_out
	##

	x = rand(length(b))
	ρᵢ₋₁ = α = ω = one(Tv)
	v = similar(b)
	p = similar(b)
	h = similar(b)
	s = similar(b)
	p = similar(b)

	# Applying preconditioner
	# Now every matrix multiplication requires preconditioning
	# r₀ = b - Ax₀
	precond_AMG!(AMG, x, n_smooth_AMG)
	r = b - AMG_out
	r₀ = rand(Tv, length(b))
	ρᵢ₋₁ = r₀ ⋅ r
	p .= r
	for iter ∈ 1:n_iter_BiCGStab
		# v = Apᵢ₋₁
		precond_AMG!(AMG, p, n_smooth_AMG)
		v .= AMG_out
		α = ρᵢ₋₁ / dot(r₀, v)
		partial_results_and_residuals!(h, s, x, p, α, r, v)
		if norm(s) < tol
			return h
		end
		# t = As
		precond_AMG!(AMG, s, n_smooth_AMG)
		ω = dot(AMG_out, s) / dot(AMG_out, AMG_out)
		results_and_residuals!(x, r, h, s, ω, AMG_out)
		if norm(r) < tol
			return x
		end
		ρᵢ = r₀ ⋅ r
		β = (ρᵢ / ρᵢ₋₁) * (α / ω)
		next_iteration_values!(p, r, v, ω, β)
		ρᵢ₋₁ = ρᵢ
	end
	return x
end

# parallel version fully working
function bicgstab_AMG_threads!(AMG::AMG_data{Tv, Ti}, b::Vector{Tv}, n_iter_BiCGStab, n_smooth_AMG, n_threads; tol = 1e-10) where {Tv, Ti}

	AMG_out = AMG.levels[1].x

	# Apply preconditioning to vector b
	AMG.levels[1].b .= b
	AMG_out .= 0
	AMG_threads!(AMG, 1, n_smooth_AMG, n_threads)
	b .= AMG_out
	##

	x = rand(Tv, length(b))
	ρᵢ₋₁ = α = ω = one(Tv)
	v = similar(b)
	p = similar(b)
	h = similar(b)
	s = similar(b)
	p = similar(b)

	# Applying preconditioner
	# Now every matrix multiplication requires preconditioning
	# r₀ = b - Ax₀
	precond_AMG_threads!(AMG, x, n_smooth_AMG, n_threads)
	r = b - AMG_out
	r₀ = rand(Tv, length(b))
	ρᵢ₋₁ = r₀⋅r
	p .= r
	for _ ∈ 1:n_iter_BiCGStab
		# v = Apᵢ₋₁
		precond_AMG_threads!(AMG, p, n_smooth_AMG, n_threads)
		v .= AMG_out
		α = ρᵢ₋₁ / dot(r₀, v)
		partial_results_and_residuals_threads!(h, s, x, p, α, r, v, n_threads)
		if norm(s) < tol
			return h
		end
		# t = As
		precond_AMG_threads!(AMG, s, n_smooth_AMG, n_threads)
		ω = dot(AMG_out, s) / dot(AMG_out, AMG_out)
		results_and_residuals_threads!(x, r, h, s, ω, AMG_out, n_threads)
		if norm(r) < tol
			return x
		end
		ρᵢ = dot(r₀, r)
		β = (ρᵢ / ρᵢ₋₁) * (α / ω)
		next_iteration_values_threads!(p, r, v, ω, β, n_threads)
		ρᵢ₋₁ = ρᵢ
	end
	return x
end
