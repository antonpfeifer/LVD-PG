function recovery_should_pause(epoch_seconds,now,deadline)
    reserve=max(7200.0,2.0*epoch_seconds+900.0)
    deadline-now < reserve
end
function recovery_budget_guard(log)
    haskey(ENV,"RECOVERY_DEADLINE_UNIX") || return
    estimate=0.0
    if isfile(log)
        for line in eachline(log)
            row=JSON.loads(line)
            haskey(row,"seconds") && (estimate=max(estimate,Float64(row["seconds"])))
        end
    end
    if recovery_should_pause(estimate,time(),parse(Float64,ENV["RECOVERY_DEADLINE_UNIX"]))
        println("RECOVERY_SAFE_REQUEUE: yielding between completed epochs; saved state is preserved")
        flush(stdout)
        exit(85)
    end
end
