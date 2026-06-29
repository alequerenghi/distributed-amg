using Plots
using SparseArrays
using LinearAlgebra
include("AMG.jl")

# 1. Level 1: The Fine Grid (Structured, banded matrix)
# Simulating a 2D Laplacian on a 16x16 grid (256 points total)
N1 = 50
A1 = Laplace_2D_9P(N1)

P = get_interpolant(A1, .2, 2)

# 2. Level 2: First Coarsening (Smaller, starting to lose structure)
# Galerkin projections naturally increase stencil sizes, filling in bands.
A2 = P * A1 * P'

# 3. Level 3: Second Coarsening (Much smaller, highly unstructured)
P = get_interpolant(A2, .2, 2)
A3 = P * A2 * P'

# 4. Level 4: The Coarsest Grid (Tiny, almost completely dense)
P = get_interpolant(A3, .2, 2)
A4 = P * A3 * P'

# --- Plotting the Hierarchy ---
global_lims = (1, N1)

# Create individual spy plots for each matrix
p1 = spy(A1,  title="Level 1 (Fine)\n$(A1.n) x $(A1.n)", legend=nothing, ticks=round.(Int, range(1, size(A1, 1), length=4)), c=:viridis)
p2 = spy(A2,  title="Level 2 \n$(A2.n) x $(A2.n)", legend=nothing, ticks=round.(Int, range(1, size(A2, 1), length=4)), c=:viridis)
p3 = spy(A3,  title="Level 3 \n$(A3.n) x $(A3.n)", legend=nothing, ticks=round.(Int, range(1, size(A3, 1), length=4)), c=:viridis)
p4 = spy(A4,  title= "Level 4 (Coarse)\n$(A4.n) x $(A4.n)", legend=nothing, ticks=round.(Int, range(1, size(A4, 1), length=4)), c=:viridis)

total_size = size(A1, 1) + size(A2, 1) + size(A3, 1) + size(A4, 1)
custom_layout = grid(1, 4, widths=[0.5, 0.25, 0.15, 0.10])


# Combine them side-by-side into a single figure
hierarchy_plot = plot(
    p1, p2, p3, p4, 
    layout  = (1, 4),
    size = (1000, 300),         # Wide aspect ratio
    framestyle = :box,          # Draw a clean box around each matrix
    grid = false,               # Turn off the background grid
    # margin = 5Plots.mm,          # Give them some breathing room
    titlefontsize  = 10
)

# Display the plot
# display(hierarchy_plot)

println(size(A4))
println("Max: $(maximum(A4.nzval)), Min: $(minimum(A4.nzval))")
# Optional: Save it directly as a high-resolution PDF for your LaTeX thesis
savefig(hierarchy_plot, "amg_sparsity_hierarchy.pdf")
