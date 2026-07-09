using CSV
using DataFrames
using Statistics
using Plots

function plot_speedup_filtered(filename::String)
    df = CSV.read(filename, DataFrame)
    gr() # Load the GR rendering backend
    
    upper_a = df.Eff_Max .- df.Eff
    lower_a = df.Eff .- df.Eff_Min
    image = plot(df.MPI_Ranks, df.Eff,
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        ribbon=(lower_a, upper_a),
        color = :royalblue,
        fillcolor = :lightgrey,
        label = "Actual Efficiency",
        xlabel = "MPI Ranks",
        ylabel = "Efficiency Factor",
        title = "AMG Parallel Efficiency 50×10⁶",
        legend = :bottomleft,
        grid = true,
        ylims = (40, 105)
    )
    
    ideal_ranks = [1, 100]
    plot!([1, 50], [100, 100],
        linestyle = :dash,
        linewidth = 1.5,
        color = :grey,
        label = "Ideal efficiency",
        background_color = :transparent,
        background_color_inside = :white,
        dpi = 200
    )
    outfilename = splitext(basename(filename))[1]
    savefig(image, "$outfilename.png")
end

# Run the plotting script
if abspath(PROGRAM_FILE) == @__FILE__
    plot_speedup_filtered(ARGS[1])
end
