getGithubUpPath() = "/home/zamolo/github/up"

function writeGithubUpFile(basename::AbstractString, content::AbstractString)
    githubUpPath = getGithubUpPath()
    pathExists = ispath(githubUpPath)
    if pathExists
        filename = joinpath(githubUpPath, basename)
        open(filename, "w") do file
            write(file, content)
        end
    end
    return nothing
end