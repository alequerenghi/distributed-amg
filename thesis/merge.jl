using CSV
using DataFrames

function merge_csv_files(directory::String = ".")
    # 1. Get all files in the directory ending with .csv
    all_files = readdir(directory, join=true)
    csv_files = filter(f -> endswith(f, ".csv") && !contains(f, "merged_benchmarks"), all_files)
    
    if isempty(csv_files)
        println("No CSV files found in the specified directory.")
        return nothing
    end
    
    println("Found $(length(csv_files)) CSV files. Merging...")
    
    # 2. Read each CSV into a DataFrame and combine them
    # reduce(vcat, ...) is highly efficient for stacking DataFrames
    merged_df = reduce(vcat, CSV.read(file, DataFrame) for file in csv_files)
    
    # 3. Save the master DataFrame for future use
    output_path = joinpath(directory, "merged_benchmarks.csv")
    CSV.write(output_path, merged_df)
    println("Successfully merged into: $output_path")
    
    return merged_df
end

# Run the function in the current directory
merged_dataframe = merge_csv_files(ARGS...)
