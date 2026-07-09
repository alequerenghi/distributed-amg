using CSV
using DataFrames
using Statistics
using Plots

function plot_speedup_filtered(df::DataFrame)
    gr() # Load the GR rendering backend
    
    upper_a = df.Speedup_Max .- df.Speedup
    lower_a = df.Speedup .- df.Speedup_Min
    image = plot(df.MPI_Ranks, df.Speedup,
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        ribbon=(lower_a, upper_a),
        color = :royalblue,
        fillcolor = :lightgrey,
        label = "Actual Speedup",
        xlabel = "MPI Ranks",
        ylabel = "Speedup Factor",
        title = "AMG Parallel Speedup 50×10⁶",
        legend = :topleft,
        grid = true
    )
    
    ideal_ranks = [1, df.MPI_Ranks[end]]
    plot!(ideal_ranks, ideal_ranks,
        linestyle = :dash,
        linewidth = 1.5,
        color = :grey,
        label = "Ideal speedup",
        background_color = :transparent,
        background_color_inside = :white,
        dpi = 200
    )
    return image
end

# Run the plotting script
if abspath(PROGRAM_FILE) == @__FILE__
    plot_speedup_filtered(ARGS[1])
end
