using ProbabilisticCircuits, VariationalJuice
include(joinpath(@__DIR__, "checkpoint_io.jl"))
mktempdir() do directory
    path = joinpath(directory, "model.jpc")
    pc = PlainInputNode(1, Categorical(log.(Float32[0.3, 0.7])))
    recovery_write_mhpc(path, [pc])
    before = read(path)
    restored = read_mhpc(path)
    @assert length(restored) == 1
    @assert dist(restored[1]).logps == dist(pc).logps
    interrupted = false
    try
        recovery_write_mhpc(path, [pc]; writer=(temporary, pcs)->begin
            write(temporary, "jpc 4\nC 0 0 1 -0.7")
            error("Simulated interrupted checkpoint write")
        end)
    catch error
        @assert occursin("Simulated interrupted checkpoint write", sprint(showerror, error))
        interrupted = true
    end
    @assert interrupted
    @assert read(path) == before
    @assert length(read_mhpc(path)) == 1
    println("PASS: interrupted write preserves the previous readable checkpoint")
end
