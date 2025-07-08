function getLastUpdateTime()
    lastUpdateTime = 0.0
    files = readdir()
    for file in files
        if isfile(file)
            updateTime = mtime(file)
            if updateTime > lastUpdateTime
                lastUpdateTime = updateTime
            end
        end
    end
    return lastUpdateTime
end

function commit()
    gitCommands = [ `git checkout --orphan TEMP_BRANCH`,
                    `git add -A`,
                    `git commit -am "Up"`,
                    `git branch -D main`,
                    `git branch -m main`,
                    `git push -f origin main` ]
    for command in gitCommands
        run(command)
    end
    return nothing
end

function savePlot()
    run(`python3 plot.py`)
    return nothing
end

function waitForUpdatesToCommit()
    seconds = 1
    minutes = 60 * seconds
    hours   = 60 * minutes
    minimumTimeBetweenCommits = 30 * minutes
    maximumTimeBetweenCommits = 12 * hours
    timeBetweenUpdateChecks   =  1 * minutes

    lastUpdateTime = getLastUpdateTime()
    lastCommitTime = time()
    timeFromLastCommit = 0.0
    while timeFromLastCommit < maximumTimeBetweenCommits
        updateTime = getLastUpdateTime()
        filesHaveBeenUpdated = updateTime > lastUpdateTime + 1
        if filesHaveBeenUpdated
            thisTime = time()
            timeFromLastCommit = thisTime - lastCommitTime
            commitAllowed = timeFromLastCommit > minimumTimeBetweenCommits
            if commitAllowed
                lastUpdateTime = updateTime
                lastCommitTime = thisTime
                savePlot()
                commit()
            end
        end
        sleep(timeBetweenUpdateChecks)
    end
    return nothing
end

waitForUpdatesToCommit()