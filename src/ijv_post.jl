"List of `n` elements with idx `i`, `j` and value `v`"
struct ijv_post{Tij, Tv}
	i::Vector{Tij}
	j::Vector{Tij}
	v::Vector{Tv}
	ix_write::Vector{Tij}
	function ijv_post{Tij, Tv}(N_coefficients) where {Tij, Tv}
		i = Vector{Tij}(undef, N_coefficients)
		j = Vector{Tij}(undef, N_coefficients)
		v = Vector{Tv}(undef, N_coefficients)
		ix_write = [one(Tij)]
		return new(i, j, v, ix_write)
	end
end

"Double the available spaces"
function double_space!(ijv::ijv_post{Tij, Tv}) where {Tij, Tv}
	N = length(ijv.i)
	Base._growend!(ijv.i, N)
	Base._growend!(ijv.j, N)
	Base._growend!(ijv.v, N)
	return nothing
end
import Base.push!
"Add v at position [i, j]"
function push!(ijv::ijv_post{Tij, Tv}, i::Tij, j::Tij, v::Tv) where {Tij, Tv}
	ix = ijv.ix_write[1] # current writing pointer
	if ix > length(ijv.i) # if not enough space
		double_space!(ijv)
	end
	ijv.i[ix] = i
	ijv.j[ix] = j
	ijv.v[ix] = v
	ijv.ix_write[1] = ix + 1
	return nothing
end
