include("convert.jl")
include("../../AMG.jl")
#
using SparseArrays

# Create a CSC sparse matrix
A = sparse([1, 2, 3], [4, 5, 6], [7.0, 8.0, 9.0])

# Try the conversion
converted_A = convert_to_cusparse(A)

println("Original CSC matrix:")
display(A)

println("Converted dense matrix:")
display(converted_A)