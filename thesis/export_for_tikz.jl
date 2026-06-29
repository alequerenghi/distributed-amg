using DataFrames
using Statistics
using CSV

df = CSV.read(ARGS[1], DataFrame)

cpu_types = unique(df.CPU_Model)
println("Choose CPU type:")
for (i, cpu) ∈ enumerate(cpu_types)
    println("$cpu:\t#$i")
end
cpu = cpu_types[parse(Int, readline())]
filter!(row -> cpu == row.CPU_Model, df)

m = unique(df.Matrix)
println("Choose matrix:")
for (i, p) ∈ enumerate(m)
    println("$p:\t#$i")
end
matrix = m[parse(Int, readline())]
filter!(row -> matrix == row.Matrix, df)

# 2. Your aggregation method (with an explicit sort step added)
df_final = combine(groupby(df, :MPI_Ranks), 
    :Time => minimum => :Time_Min, 
    :Time => maximum => :Time_Max, 
    :Time => median => :Time
)
sort!(df_final, :MPI_Ranks) # <--- CRITICAL STEP

# 3. Extract baseline parameters from the first row
base_rank = df_final.MPI_Ranks[1]
t_min_base = df_final.Time_Min[1]
t_max_base = df_final.Time_Max[1]
t_med_base = df_final.Time[1]

# 4. Compute Speedups and drop the original Time columns
df_speedup = transform(df_final,
    :Time_Min => (t -> (t_med_base ./ t) .* base_rank) => :Speedup_Min,
    :Time_Max => (t -> (t_med_base ./ t) .* base_rank) => :Speedup_Max,
    :Time     => (t -> (t_med_base ./ t) .* base_rank) => :Speedup
)

# Remove the old time columns to match your summary CSV requirements
select!(df_speedup, Not([:Time_Min, :Time_Max, :Time]))
insertcols!(df_speedup, :CPU_Model => cpu, :Matrix => matrix)
CSV.write("$(matrix)_$cpu.csv", df_speedup)
