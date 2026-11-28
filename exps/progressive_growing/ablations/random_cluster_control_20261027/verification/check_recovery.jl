include(joinpath(ENV["RANDOM_CLUSTER_EXP"],"train.jl"))
source = pycall(pybuiltin("str"),String,CONTROL.checkpoint(61))
pcs = read_mhpc(source)
graph = graph_signature(pcs)
Random.seed!(7701); init_parameters(pcs;perturbation=0.4)
parameters = parameter_vector(pcs)
other = read_mhpc(source)
init_parameters(other;perturbation=0.0)
Random.seed!(7701); init_parameters(other;perturbation=0.4)
@assert parameter_vector(other) == parameters
@assert graph_signature(pcs) == graph == graph_signature(other)
mktempdir() do folder
    commit_checkpoint(pcs,folder,5,7701,"test-manifest")
    committed = JSON.loads(read(joinpath(folder,"state.json"),String))
    path = joinpath(folder,String(committed["checkpoint"]))
    @assert bytes2hex(sha256(read(path))) == String(committed["checkpoint_sha256"])
    @assert graph_signature(read_mhpc(path)) == graph
    old_hash = bytes2hex(sha256(read(path)))
    # Simulate a crash after writing the inactive slot but before state commit.
    inactive = "checkpoint_slot$(1-Int(committed["slot"])).jpc.gz"
    init_parameters(other;perturbation=0.0)
    atomic_pc(joinpath(folder,inactive),other)
    unchanged = JSON.loads(read(joinpath(folder,"state.json"),String))
    @assert String(unchanged["checkpoint"]) == String(committed["checkpoint"])
    @assert bytes2hex(sha256(read(path))) == old_hash
    # A successful subsequent commit switches slots and retains the prior one.
    commit_checkpoint(pcs,folder,10,7701,"test-manifest")
    next = JSON.loads(read(joinpath(folder,"state.json"),String))
    @assert Int(next["epoch"]) == 10 && Int(next["slot"]) != Int(committed["slot"])
    @assert isfile(path)
end
println("PASS: real-graph parameter reset is independent of trained values; topology/sharing retained; interrupted checkpoint writes preserve committed state")
