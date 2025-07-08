
function direct_interpolation_from_CF(A::SparseMatrixCSC{Tv,Ti}, node_status, θ::Tv) where {Tv, Ti}

    N      = size(A, 2)
    coarse = node_status .== 1
    n      = sum(coarse)

    F2C = zeros(Ti, N)
    F2C[coarse] .= 1:n

    u         = one(Tv)
    zv        = zero(Tv)

    ijv = ijv_post{Ti, Tv}(1000)
    for i ∈ rowrange(A)
        if node_status[i] == 2 # F-node
            nzr_i         = nzr(A, i)
            max_aj = max_negative_off_diagonals_in_row!(A, i, nzr_i)
            threshold     = θ * max_aj
            aD            = u
            sum_off_diagonal  = zv
            sum_off_diagonalC = zv
            ix1 = ijv.ix_write[1]
            for k ∈ nzr_i
                j = A.rowval[k]
                v = A.nzval[k]
                if j == i
                    aD = v
                else
                    sum_off_diagonal += v
                    if -v > threshold && coarse[j]
                        sum_off_diagonalC += v
                        jC = F2C[j]
                        push!(ijv, i, jC, v)
                    end
                end
            end
            ix2 = ijv.ix_write[1] - 1
            αᵢ = -sum_off_diagonal / ( sum_off_diagonalC * aD )
            for ix = ix1 : ix2
                ijv.v[ix] *= αᵢ
            end
        else
            iC = F2C[i]
            push!(ijv, i, iC, u)
        end
    end
    f = 1 : (ijv.ix_write[1] - 1)
    P = sparse(ijv.j[f], ijv.i[f], ijv.v[f], n, N) # occhio che restituisce P per righe
    return P
end


function direct_interpolation_EPT_from_CF(A::SparseMatrixCSC{Tv,Ti}, node_status, θ::Tv) where {Tv, Ti}

    N      = size(A, 2)
    coarse = node_status .== 1
    n      = sum(coarse)

    F2C = zeros(Ti, N)
    F2C[coarse] .= 1:n

    #minus_one = convert(Tv, -1)
    u         = one(Tv)
    zv        = zero(Tv)

    ijv = ijv_post{Ti, Tv}(1000)
    for i ∈ rowrange(A)
        if node_status[i] == 2 # F-node
            nzr_i         = nzr(A, i)
            #max_aj, tmp_λ = off_diagonals_in_row(A, i, nzr_i, minus_one) # max abs(off-diagonal)
            max_aj = max_negative_off_diagonals_in_row!(A, i, nzr_i)
            threshold     = θ * max_aj
            aD            = zv
            sum_off_diagonal  = zv
            #sum_off_diagonal⁻  = zv
            sum_off_diagonalC = zv
            #sum_off_diagonalC⁻ = zv
            ix1 = ijv.ix_write[1]
            for k ∈ nzr_i
                j = A.rowval[k]
                v = A.nzval[k]
                if j == i
                    aD += v
                else
                    if v < 0
                        sum_off_diagonal += v
                        if -v > threshold && coarse[j]
                            sum_off_diagonalC += v
                            jC = F2C[j]
                            push!(ijv, i, jC, v)
                        end
                    else
                        aD += v
                    end
                end
            end
            ix2 = ijv.ix_write[1] - 1
            αᵢ = -sum_off_diagonal / ( sum_off_diagonalC * aD )
            for ix = ix1 : ix2
                ijv.v[ix] *= αᵢ
            end
        else
            iC = F2C[i]
            push!(ijv, i, iC, u)
        end
    end
    f = 1 : (ijv.ix_write[1] - 1)
    P = sparse(ijv.j[f], ijv.i[f], ijv.v[f], n, N)
    return P
end
