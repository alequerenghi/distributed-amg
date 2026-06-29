using CSV
using DataFrames
using Statistics
using Plots

function plot_speedup_filtered(merged_csv_path::String = "merged_benchmarks.csv")
    # 1. Load the merged data
    if !isfile(merged_csv_path)
        error("Merged CSV file not found. Please run the merge script first.")
    end
    df = CSV.read(merged_csv_path, DataFrame)
    
    # 2. Filter strictly for rows where Points == 25,000,000
    # Casting to string handles cases where the column is parsed as Int or Float
    df_filtered = filter(row -> string(row.Points) == "25000000", df)
    
    if isempty(df_filtered)
        error("No data points found matching exactly 25,000,000 points. Check your data.")
    end
    
    # 3. Aggregate iterations by MPI_Ranks using the MEDIAN as the estimator
    df_agg = combine(groupby(df_filtered, :MPI_Ranks), :Time => median => :Median_Time)
    sort!(df_agg, :MPI_Ranks)
    
    # 4. Determine the baseline (smallest rank count available for the 25M workload)
    base_rank = df_agg.MPI_Ranks[1]
    base_time = df_agg.Median_Time[1]
    
    # 5. Calculate Parallel Speedup relative to our base rank
    df_agg.Speedup = (base_time ./ df_agg.Median_Time) .* base_rank
    
    # 6. Generate the Plot
    gr() # Load the GR rendering backend
    
    # Plot Actual Scaling Performance
    plot(df_agg.MPI_Ranks, df_agg.Speedup,
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        color = :darkgreen,
        label = "Actual Speedup (Median)",
        xlabel = "Number of MPI Ranks",
        ylabel = "Speedup Factor",
        title = "AMG Parallel Speedup (25M Workload)",
        legend = :topleft,
        grid = true
    )
    
    # Plot Ideal Linear Scaling Line for reference
    ideal_ranks = [base_rank, df_agg.MPI_Ranks[end]]
    plot!(ideal_ranks, ideal_ranks,
        linestyle = :dash,
        linewidth = 1.5,
        color = :red,
        label = "Ideal Line (Linear)"
    )
    
    # 7. Save the visualization
    savefig("amg_speedup_25M_median.png")
    println("Plot successfully generated and saved as 'amg_speedup_25M_median.png'")
    
    # Display the aggregated data table in the terminal for verification
    println("\nAggregated Scaling Data:")
    println(df_agg)
end

# Run the plotting script
plot_speedup_filtered(ARGS[1])
