struct VisitedList
    visited::Vector{Bool}
    list   ::Vector{Int64}
    ix_list::Vector{Int64}
    function VisitedList(N::Int, max_list::Int)
        visited = Vector{Bool}(undef, N)
        visited[:] .= false
        list = Vector{Int64}(undef, max_list)
        ix_list = [0]
        new(visited, list, ix_list)
    end
end

function push_in_VL!(VL::VisitedList, item::Int64)::Nothing
    VL.visited[item] = true
    VL.ix_list[1] += 1
    VL.list[VL.ix_list[1]] = item
    return nothing
end

function free_VL!(VL::VisitedList)::Nothing
    for ix = 1 : VL.ix_list[1]
        item = VL.list[ix]
        VL.visited[item] = false
    end
    VL.ix_list[1] = 0
    return nothing
end

function condest(A, p::Int, tol)
    N = size(A, 1)
    v = rand(Float64,N) .- .5
    for i = 1 : 100
      v /= norm(v,p)
      v .= A*v
    end
    LMax = norm(v, p)

    v = rand(Float64,N) .- .5
    ILU_A = ilu(A, τ=tol)
    for i = 1 : 15
      v /= norm(v,p)
      v .= bicgstabl(A, v, 2, Pl = ILU_A, abstol=0, reltol=0, max_mv_products=10)
      show(LMax*norm(v, p))
      println()
    end
    return LMax*norm(v, p)
end

function search_outliers(uvw::Array{Array{Array{Float64,1},1},1};val::Float64=0.9)
    nu = uvw[1][1].^2+uvw[2][1].^2+uvw[3][1].^2
    nu = nu / maximum(nu)
    return sort!(findall(nu.>val),rev=true)[1]
end

function search_outliers(scal_field::Array{Float64,1};val::Float64=0.9)
    nu = (scal_field / maximum(scal_field)).^2
    return sort!(findall(nu.>val),rev=true)[1]
end
