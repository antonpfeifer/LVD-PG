using CUDA, ProbabilisticCircuits, VariationalJuice, PyCall, Random, SHA
const PC = ProbabilisticCircuits
const VJ = VariationalJuice
const EXP = ENV["RANDOM_CLUSTER_EXP"]
pushfirst!(PyVector(pyimport("sys")["path"]), EXP)
const CONTROL = pyimport("control")
const JSON = pyimport("json")
host(x::PyObject) = Array(PyArray(x))
host(x::AbstractArray) = Array(x)
json_dumps(value) = String(JSON.dumps(value;default=py"lambda x: x.tolist()"))

function atomic_json(path, value)
    temporary = path * ".pending"
    write(temporary, json_dumps(value))
    mv(temporary, path; force=true)
end

function atomic_pc(path, pcs)
    temporary = path * ".pending.jpc.gz"
    buffer = IOBuffer()
    write(buffer, summate(pcs...), PC.JpcFormat())
    open(temporary, "w") do io
        zipped = PC.GzipCompressorStream(io; level=1)
        try; write(zipped, take!(buffer)); finally; close(zipped); end
    end
    mv(temporary, path; force=true)
end

function commit_checkpoint(pcs, folder, epoch, seed, manifest)
    statefile = joinpath(folder,"state.json")
    slot = isfile(statefile) ? 1-Int(JSON.loads(read(statefile,String))["slot"]) : 0
    filename = "checkpoint_slot$(slot).jpc.gz"
    path = joinpath(folder,filename)
    atomic_pc(path,pcs)
    # Only the inactive slot is overwritten; state commits the new generation.
    atomic_json(statefile,Dict("epoch"=>epoch,"seed"=>seed,"manifest_sha256"=>manifest,
        "slot"=>slot,"checkpoint"=>filename,"checkpoint_sha256"=>bytes2hex(sha256(read(path)))))
end

function emit(path, value)
    encoded = json_dumps(value)
    open(path, "a") do io; println(io, encoded); end
    println(encoded); flush(stdout)
end

function graph_signature(pcs)
    seen = IdDict{ProbCircuit,Int}(); records = Any[]
    function visit(n)
        haskey(seen,n) && return seen[n]
        children = isinput(n) ? Int[] : [visit(c) for c in inputs(n)]
        record = isinput(n) ? ("C",Int(randvar(n)),length(dist(n).logps)) : (ismul(n) ? "P" : "S",children)
        push!(records,record); seen[n] = length(records)
    end
    roots = [visit(pc) for pc in pcs]
    bytes2hex(sha256(json_dumps((records,roots))))
end

function parameter_vector(pcs)
    root = summate(pcs...); values = Float32[]
    foreach(root) do n
        if isinput(n); append!(values, dist(n).logps)
        elseif issum(n) && n !== root; append!(values,n.params); end
    end
    values
end

function masked(y)
    out = Array{Union{Missing,Int32}}(undef,size(y))
    for i in eachindex(y); out[i] = y[i] < 0 ? missing : Int32(y[i]); end
    out
end

"""One true marginal-head EM epoch; responsibilities refreshed every minibatch."""
function marginal_epoch!(mh, data; batch_size, pseudocount, inertia, shuffle=true)
    bpc = mh.bpc; n = size(data,1); heads = length(mh.root_ids)
    nodes = length(bpc.nodes); edges = length(bpc.edge_layers_down.vectors)
    mars = CUDA.zeros(Float32,batch_size,nodes)
    flows = similar(mars); edge_aggr = CUDA.zeros(Float32,edges); node_aggr = CUDA.zeros(Float32,nodes)
    # The mask is indexed by original row ID by the existing flow code.
    responsibilities = CUDA.zeros(Float32,n,heads)
    head_ll = CUDA.zeros(Float32,batch_size,heads)
    root_ids = Int.(Array(mh.root_ids))
    ids = cu(Int32.(shuffle ? randperm(n) : collect(1:n)))
    total_ll = 0.0; used = (n ÷ batch_size) * batch_size
    for start in 1:batch_size:used
        batch = @view ids[start:start+batch_size-1]
        edge_aggr .= 0f0
        PC.clear_input_node_mem(bpc; rate=0, debug=false)
        VJ.eval_multi_head_pc(mars,mh,data,batch; mine=2,maxe=32,soft_reg=0.0,soft_reg_width=3,debug=false)
        for h in 1:heads; @views head_ll[:,h] .= mars[:,root_ids[h]]; end
        peak = maximum(head_ll;dims=2)
        probs = exp.(head_ll .- peak)
        den = sum(probs;dims=2)
        posterior = probs ./ den
        responsibilities[batch,:] .= posterior
        total_ll += Float64(sum(peak .+ log.(den) .- log(Float32(heads))))
        VJ.multi_head_flows_circuit(flows,edge_aggr,mh,responsibilities,mars,batch,nothing;mine=2,maxe=32,debug=false)
        VJ.input_flows_circuit_with_reg(flows,bpc,data,batch;mine=2,maxe=32,soft_reg=0.0,soft_reg_width=3,debug=false,weights=nothing)
        PC.add_pseudocount(edge_aggr,node_aggr,bpc,pseudocount;debug=false)
        PC.aggr_node_flows(node_aggr,bpc,edge_aggr;debug=false)
        PC.update_params(bpc,node_aggr,edge_aggr;inertia=inertia,debug=false)
        PC.update_input_node_params(bpc;pseudocount=pseudocount,inertia=inertia,debug=false)
    end
    CUDA.synchronize()
    @assert isfinite(total_ll)
    total_ll/used
end

function validate_checkpoint(pcs, train, evaluation, cid, folder; require_original=true)
    probe = Int32.(vcat(train[1:min(8,size(train,1)),:], evaluation[1:min(8,size(evaluation,1)),:], fill(-1,1,50)))
    mh = CuMultiHeadBitsProbCircuit(pcs)
    observed = Array(loglikelihoods(mh,cu(masked(probe)),nothing;batch_size=min(32,size(probe,1))))
    @assert all(isfinite,observed)
    path = joinpath(folder,"last.jpc.gz"); atomic_pc(path,pcs)
    check = CONTROL.verify_checkpoint(cid,path,probe,observed;require_original=require_original)
    mh = nothing; GC.gc(); CUDA.reclaim()
    check
end

function train_component(cid, seed; smoke=false)
    folder = joinpath(EXP,smoke ? "smoke" : "runs",string(seed),string(cid)); mkpath(folder)
    isfile(joinpath(folder,"DONE.json")) && return
    tr, va, meta = CONTROL.inputs(cid)
    train = Int32.(host(tr)); evaluation = Int32.(host(va))
    if smoke; train = train[1:min(256,size(train,1)),:]; end
    epochs = smoke ? 2 : 50
    manifest = bytes2hex(sha256(read(joinpath(EXP,"PREPARED.json"))))
    statefile = joinpath(folder,"state.json")
    epoch0 = 0
    if isfile(statefile)
        state = JSON.loads(read(statefile,String))
        @assert String(state["manifest_sha256"]) == manifest && Int(state["seed"]) == seed
        epoch0 = Int(state["epoch"])
        path = joinpath(folder,String(state["checkpoint"]))
        @assert bytes2hex(sha256(read(path))) == String(state["checkpoint_sha256"])
        pcs = read_mhpc(path)
    else
        pcs = read_mhpc(String(meta["checkpoint"]))
        before_graph = graph_signature(pcs); trained_parameters = parameter_vector(pcs)
        Random.seed!(seed+cid); CUDA.seed!(seed+cid)
        init_parameters(pcs;perturbation=0.4)
        @assert graph_signature(pcs) == before_graph
        @assert parameter_vector(pcs) != trained_parameters
        if smoke
            # Reset must be independent of the checkpoint's learned values.
            other = read_mhpc(String(meta["checkpoint"])); init_parameters(other;perturbation=0.0)
            Random.seed!(seed+cid); init_parameters(other;perturbation=0.4)
            @assert parameter_vector(other) == parameter_vector(pcs)
            other = nothing
        end
        emit(joinpath(folder,"progress.jsonl"),Dict("kind"=>"initialization","seed"=>seed,"cid"=>cid,
            "graph_signature"=>before_graph,"random_reset"=>true,"supervised_heads_used"=>false))
        validate_checkpoint(pcs,train,evaluation,cid,folder)
        commit_checkpoint(pcs,folder,0,seed,manifest)
    end
    graph = graph_signature(pcs)
    mh = CuMultiHeadBitsProbCircuit(pcs); gpu = cu(train)
    for epoch in epoch0+1:epochs
        Random.seed!(seed+cid+epoch*1000); CUDA.seed!(seed+cid+epoch*1000)
        inertia = 0.9 + (0.99-0.9)*(epoch-1)/50
        ll = 0.0
        seconds = @elapsed ll = marginal_epoch!(mh,gpu;batch_size=min(256,size(train,1)),pseudocount=0.1,inertia=inertia)
        update_parameters(mh)
        @assert graph_signature(pcs) == graph
        if epoch % 5 == 0 || epoch == epochs
            commit_checkpoint(pcs,folder,epoch,seed,manifest)
        end
        emit(joinpath(folder,"progress.jsonl"),Dict("kind"=>"epoch","cid"=>cid,"seed"=>seed,
            "epoch"=>epoch,"training_mean_loglikelihood"=>ll,"seconds"=>seconds,"inertia"=>inertia))
        if haskey(ENV,"CONTROL_DEADLINE") && time()+max(900.0,2*seconds) > parse(Float64,ENV["CONTROL_DEADLINE"])
            commit_checkpoint(pcs,folder,epoch,seed,manifest)
            println("SAFE_REQUEUE: saved complete epoch"); flush(stdout); exit(85)
        end
        GC.gc(false)
    end
    mh = gpu = nothing; GC.gc(); CUDA.reclaim()
    check = validate_checkpoint(pcs,train,evaluation,cid,folder)
    atomic_json(joinpath(folder,"VALIDATED.json"),check)
    if smoke
        atomic_json(joinpath(folder,"SMOKE_PASS.json"),Dict("cid"=>cid,"seed"=>seed,"epochs"=>epochs,"verified"=>check))
    else
        CONTROL.score(cid,seed,folder)
    end
    pcs = train = evaluation = nothing; GC.gc(); CUDA.reclaim()
end

if abspath(PROGRAM_FILE) == @__FILE__
    task = parse(Int,ARGS[1]); seed_index, shard = divrem(task,20)
    seeds = [20261027,20271027,20281027]
    @assert 0 <= seed_index < length(seeds)
    for cid in shard*10+1:(shard+1)*10; train_component(cid,seeds[seed_index+1]); end
end
