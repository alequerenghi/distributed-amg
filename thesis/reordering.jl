using Plots
using SparseArrays
using LinearAlgebra
using Metis
include("../AMG.jl")

# 1. Level 1: The Fine Grid (Structured, banded matrix)
# Simulating a 2D Laplacian on a 16x16 grid (256 points total)
A = Laplace_2D_9P(20)


o = Metis.partition(Metis.graph(A), 4)
perm = sortperm(o)
# 2. Level 2: First Coarsening (Smaller, starting to lose structure)
# Galerkin projections naturally increase stencil sizes, filling in bands.
A2 = A[perm, :]

# 3. Level 3: Second Coarsening (Much smaller, highly unstructured)
A3 = A[perm, perm]

# 4. Level 4: The Coarsest Grid (Tiny, almost completely dense)

# --- Plotting the Hierarchy ---

# Create individual spy plots for each matrix
p1 = spy(A,  title="Original matrix", legend=nothing, c=cgrad(:blues, rev=true))
p2 = spy(A2,  title="Row-sorted matrix", legend=nothing, c=cgrad(:blues, rev=true))
p3 = spy(A3,  title="Row- and column-sorted matrix", legend=nothing, c=cgrad(:blues, rev=true))



# Combine them side-by-side into a single figure
hierarchy_plot = plot(
    p1, p2, p3,
    layout  = (1, 3),
    size = (1000, 300),         # Wide aspect ratio
    framestyle = :box,          # Draw a clean box around each matrix
    grid = false,               # Turn off the background grid
    # margin = 5Plots.mm,          # Give them some breathing room
    titlefontsize  = 10,
    background_color = :transparent,
    background_color_inside = :white,
    dpi = 300
)

# Display the plot
# display(hierarchy_plot)
savefig(hierarchy_plot, "reordering.png")
