include("../AMG.jl")

function main(matrix_filename::String, save_dir::String)
    MPI.Init()

    comm = MPI.COMM_WORLD
    myrank  = MPI.Comm_rank(comm)
    root    = 0

    if root == myrank
        if endswith(matrix_filename, ".bin")
            A = deserialize(matrix_filename)
            A = sparse(-A')
        else
            A = Laplace_2D_9P(parse(Int, matrix_filename))
        end
        amg = setup_MPI(A, comm)
    else
        amg = setup_MPI(nothing, comm)
    end
    matrix_outfilename  = endswith(matrix_filename, ".bin") ?
                            splitext(basename(matrix_filename))[1] :
                            "Laplace_9P_$(parse(Int, matrix_filename)^2)"
    directory_filename  = "$save_dir/$matrix_outfilename-$(MPI.Comm_size(comm))"
    if root == myrank && !isdir(directory_filename)
        mkdir(directory_filename)
    end
    MPI.Barrier(comm)
    serialize("$directory_filename/amg_$(MPI.Comm_rank(comm)).bin", amg)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end

