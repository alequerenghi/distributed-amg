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
subset!(df, :CPU_Model => ByRow(str -> cpu == str))

m = unique(df.MPI_Ranks)
println("Choose ranks, format is space separated numbers\nOptions are: $m")
ranks = parse.(Int, split(readline()))
filter!(:MPI_Ranks => in(ranks), df)

r = unique(df.Matrix)
println("Choose matrix type:\nOptions are $r")
matrix_type = readline()
subset!(df, :Matrix => ByRow(str -> startswith(str, matrix_type)))

ns = unique(df.Points)
println("Choose matrices to use, blank for all:\nOptions are $ns")
matrices = parse.(Int, split(readline()))
if 0 == length(matrices)
    matrices = ns
end
filter!(:Points => in(matrices), df)

df_final = combine(groupby(df, [:MPI_Ranks, :Matrix, :Points]),
             :Time => minimum => :Time_Min,
             :Time => maximum => :Time_Max,
             :Time => median  => :Time
            )
sort!(df_final, [:MPI_Ranks, :Points])

# 3. Extract baseline parameters from the first row
t_med_base = df_final.Time[1]

transform!(df_final,
           :Time_Min  => (t -> (t_med_base ./ t * 100))  => :Eff_Min,
           :Time_Max  => (t -> (t_med_base ./ t * 100))  => :Eff_Max,
           :Time      => (t -> (t_med_base ./ t * 100))  => :Eff
          )

select!(df_final, Not([:Time_Min, :Time, :Time_Max]))

CSV.write("weak_$cpu.csv", df_final)
