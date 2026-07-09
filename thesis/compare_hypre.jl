using CSV
using DataFrames
using Statistics
using Plots

function plot_speedup_filtered(hypredata::String, juliadata::String)
    dfHypre = CSV.read(hypredata, DataFrame)
    dfJulia = CSV.read(juliadata, DataFrame)

    gr() # Load the GR rendering backend
    
    image = plot(dfHypre.MPI_Ranks, dfHypre.Time,
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        color = :crimson,
        label = "HYPRE time",
        xlabel = "MPI Ranks",
        ylabel = "Execution time (s)",
        title = "Julia vs. BoomerAMG",
        legend = :topright,
        grid = true
    )
    
    plot!(dfJulia.MPI_Ranks, dfJulia.Time,
          marker = :star7,
          markersize = 6,
        linewidth = 1.5,
        color = :royalblue,
        label = "Julia time",
        background_color = :transparent,
        background_color_inside = :white,
        dpi = 200
    )
    savefig(image, "hypre_comparison.png")
end

# Run the plotting script
if abspath(PROGRAM_FILE) == @__FILE__
    plot_speedup_filtered(ARGS...)
end
