struct C_list{Tv, Ti}
	coefficients::Vector{Tv}
	ix::Vector{Ti}
	number_of_elements::Vector{Int}
	function C_list{Tv, Ti}(n) where {Tv, Ti}
		coefficients = zeros(Tv, n)
		ix = zeros(Ti, 10000)
		number_of_elements = [0]
		return new(coefficients, ix, number_of_elements)
	end
end

import Base.push!
function push!(C::C_list{Tv, Ti}, i::Ti, v::Tv) where {Tv, Ti}
	v_i = C.coefficients[i]
	C.coefficients[i] += v
	if v_i == zero(Tv)
		C.number_of_elements[1] += 1
		C.ix[C.number_of_elements[1]] = i
	end
	return nothing
end

function initialize!(C::C_list{Tv, Ti}) where {Tv, Ti}
	for element ∈ 1:C.number_of_elements[1]
		i = C.ix[element]
		C.coefficients[i] = zero(Tv)
	end
	C.number_of_elements[1] = 0
	return nothing
end

"Add elements of row `i` to `ijv` if above threshold"
function select_strong!(C::C_list{Tv, Ti}, ijv::ijv_post{Ti, Tv}, i::Ti, threshold::Tv) where {Tv, Ti}
	sum_off_diagonalC = zero(Tv)
	for element ∈ 1:C.number_of_elements[1]
		j = C.ix[element]
		v = C.coefficients[j]
		if -v > threshold
			push!(ijv, i, j, v)
			sum_off_diagonalC += v
		end
	end
	return sum_off_diagonalC
end

function standard_interpolation_from_CF(A::SparseMatrixCSC{Tv, Ti}, node_status, θ::Tv) where {Tv, Ti}

	N      = size(A, 2)
	coarse = node_status .== 1 # coarse (1) and fine (2)
	n      = sum(coarse)

	F2C = zeros(Ti, N)
	F2C[coarse] .= 1:n # value in range 1:n if coarse

	u  = one(Tv)
	zv = zero(Tv)

	vD = Vector{Tv}(diag(A))

	coarse_list = C_list{Tv, Ti}(n)

	ijv = ijv_post{Ti, Tv}(1000) # Float64
	for i ∈ rowrange(A)
		initialize!(coarse_list)
		if node_status[i] == 1 # C-node
			iC = F2C[i]
			push!(ijv, i, iC, u) # insert `1`
		else # F-node
			nzr_i = nzr(A, i)
			max_aj = max_negative_off_diagonals_in_row!(A, i, nzr_i)
			threshold = θ * max_aj
			sum_off_diagonal = zv

			for k ∈ nzr_i
				j = A.rowval[k]
				v = A.nzval[k]
				if j != i
					if -v > threshold
						if coarse[j]
							sum_off_diagonal += v
							jC = F2C[j]
							push!(coarse_list, jC, v) # add to coarse list if coarse below threshold
						else
							nzr_j = nzr(A, j)
							for k_nb ∈ nzr_j
								j_nb = A.rowval[k_nb]
								if j_nb != j
									v_nb = -v*A.nzval[k_nb] / vD[j]
									sum_off_diagonal += v_nb
									if coarse[j_nb]
										jC_nb = F2C[j_nb]
										push!(coarse_list, jC_nb, v_nb)
									end
								end
							end


						end
					else
						sum_off_diagonal += v
					end
				end
			end
			# controllo e correzione
			ix1 = ijv.ix_write[1]
			sum_off_diagonalC = select_strong!(coarse_list, ijv, i, threshold)
			ix2 = ijv.ix_write[1] - 1

			αᵢ = -sum_off_diagonal / (sum_off_diagonalC * vD[i])
			for ix ∈ ix1:ix2
				ijv.v[ix] *= αᵢ
			end

		end
	end
	f = 1:(ijv.ix_write[1]-1)
	P = sparse(ijv.j[f], ijv.i[f], ijv.v[f], n, N) # occhio che restituisce P per righe
	return P
end


function standard_interpolation_EPT_from_CF(A::SparseMatrixCSC{Tv, Ti}, node_status, θ::Tv) where {Tv, Ti}

	N      = size(A, 2)
	coarse = node_status .== 1
	n      = sum(coarse)

	F2C = zeros(Ti, N)
	F2C[coarse] .= 1:n

	u  = one(Tv)
	zv = zero(Tv)

	vD = Vector{Tv}(diag(A))

	coarse_list = C_list{Tv, Ti}(n)

	ijv = ijv_post{Ti, Tv}(1000)
	for i ∈ rowrange(A)
		initialize!(coarse_list)
		if node_status[i] == 2 # F-node
			nzr_i = nzr(A, i)
			max_aj = max_negative_off_diagonals_in_row!(A, i, nzr_i)
			threshold = θ * max_aj
			sum_off_diagonal = zv
			aD = vD[i]
			for k ∈ nzr_i
				j = A.rowval[k]
				v = A.nzval[k]
				if j != i
					if v < 0
						if -v > threshold
							if coarse[j]
								sum_off_diagonal += v
								jC = F2C[j]
								push!(coarse_list, jC, v)
							else
								#sum_off_diagonal += v # direct interpolation


								nzr_j = nzr(A, j)
								for k_nb ∈ nzr_j
									j_nb = A.rowval[k_nb]
									if j_nb != j
										v_nb = -v*A.nzval[k_nb] / vD[j]
										sum_off_diagonal += v_nb
										if coarse[j_nb]
											jC_nb = F2C[j_nb]
											push!(coarse_list, jC_nb, v_nb)
										end
									end
								end


							end
						else
							sum_off_diagonal += v
						end
					else
						aD += v
					end
				end
			end
			# controllo e correzione
			ix1 = ijv.ix_write[1]
			sum_off_diagonalC = select_strong!(coarse_list, ijv, i, threshold)
			ix2 = ijv.ix_write[1] - 1

			αᵢ = -sum_off_diagonal / (sum_off_diagonalC * aD)
			for ix ∈ ix1:ix2
				ijv.v[ix] *= αᵢ
			end
		else
			iC = F2C[i]
			push!(ijv, i, iC, u)
		end
	end
	f = 1:(ijv.ix_write[1]-1)
	P = sparse(ijv.j[f], ijv.i[f], ijv.v[f], n, N) # occhio che restituisce P per righe
	return P
end
