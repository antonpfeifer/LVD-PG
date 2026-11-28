"""Publish a checkpoint only after its complete temporary write succeeds."""
function recovery_write_mhpc(path, pcs; writer=write_mhpc)
    temporary = path * ".pending.jpc"
    writer(temporary, pcs)
    mv(temporary, path; force=true)
    nothing
end
