# L_solve_LDL! e U_solve_LDL! hanno numero di RHS hardcoded per efficienza, da cambiare a manina

# LDL eseguita su trasposta
function LDL_factorization!(LDL, A, p)
    @fastmath @inbounds begin
    LDL .= A
    for i = 1 : p
        partial_sum = 0.0
        for k = 1 : i-1
            partial_sum += LDL[i,k] * LDL[k,i]
        end
        LDL[i,i] -= partial_sum
        for j = i+1 : p
            partial_sum = 0.0
            for k = 1 : i-1
                partial_sum += LDL[k,i] * LDL[j,k]
            end
            LDL[j,i] -= partial_sum
            LDL[i,j]  = LDL[j,i] / LDL[i,i]
        end
    end
    end
    return nothing
end

# RHS è matrice (p x number_of_RHS)
function L_solve_LDL!(LDL, b, p)
    @fastmath @inbounds begin
    for i = 1 : p
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        #s5 = 0.0
        for k = 1 : i-1
            v   = LDL[k,i]
            s1 += v * b[k,1]
            s2 += v * b[k,2]
            s3 += v * b[k,3]
            s4 += v * b[k,4]
            #s5 += v * b[k,5]
        end
        b[i,1] -= s1
        b[i,2] -= s2
        b[i,3] -= s3
        b[i,4] -= s4
        #b[i,5] -= s5
    end
    end
    return nothing
end

# RHS è matrice (p x number_of_RHS)
function U_solve_LDL!(LDL, b, p)
    @fastmath @inbounds begin
    for i = p : -1 : 1
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        #s5 = 0.0
        for k = i+1 : p
            v   = LDL[k,i]
            s1 += v * b[k,1]
            s2 += v * b[k,2]
            s3 += v * b[k,3]
            s4 += v * b[k,4]
            #s5 += v * b[k,5]
        end
        ii = LDL[i,i]
        b[i,1] = ( b[i,1] - s1 ) / ii
        b[i,2] = ( b[i,2] - s2 ) / ii
        b[i,3] = ( b[i,3] - s3 ) / ii
        b[i,4] = ( b[i,4] - s4 ) / ii
        #b[i,5] = ( b[i,5] - s5 ) / ii
    end
    end
    return nothing
end

function solve_LDL!(LDL, b, p)
    L_solve_LDL!(LDL, b, p)
    U_solve_LDL!(LDL, b, p)
    return nothing
end
