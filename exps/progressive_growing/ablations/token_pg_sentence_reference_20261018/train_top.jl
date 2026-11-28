include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
include(joinpath(EXP,"top_core.jl"))
function main(task)
    ns=length(CFG["top_seeds"])
    arm=String(CFG["arms"][task÷ns+1]);seed=Int(CFG["top_seeds"][task%ns+1])
    folder=joinpath(EXP,"tops",arm,"seed$(seed)");mkpath(folder)
    isfile(joinpath(folder,"DONE")) && return
    Random.seed!(seed);CUDA.seed!(seed)
    data=pycall(RI.Evidence,PyObject,arm)
    hp=Int.(Array(data.hp));h=Int(CFG["top_hidden"])
    statefile=joinpath(folder,"state.json");last=joinpath(folder,"last.jpc");bestfile=joinpath(folder,"best.jpc")
    if isfile(statefile)
        state=pycall(JSONMOD.loads,PyAny,read(statefile,String))
        root=read_mhpc(last)[1];first_epoch=Int(state["last_epoch"])+1
        best=Float64(state["best_bpt"]);bestep=Int(state["best_epoch"]);stale=Int(state["stale"])
    else
        init_py,prototypes=data.initial_probabilities(seed,h)
        initial=[Float32.(Array(a)) for a in init_py]
        root=build_top(hp,initial,h)
        check=validate_top(root,block_evidence(data,"dev",0,min(8,Int(data.n("dev")))))
        bpc0=CuBitsProbCircuit(root);baseline=full_score(bpc0,data,"dev")
        best=Float64(baseline["bpt"]);bestep=0;stale=0;first_epoch=1
        save_model(bestfile,root);save_model(last,root)
        state=Dict("arm"=>arm,"seed"=>seed,"last_epoch"=>0,"best_epoch"=>0,"best_bpt"=>best,"stale"=>0,
            "prototype_training_rows"=>prototypes,"checks"=>check,"baseline_dev"=>baseline,"heads_per_position"=>hp)
        atomic_dump(statefile,state);emit(joinpath(folder,"progress.jsonl"),state)
        bpc0=nothing;GC.gc();CUDA.reclaim()
    end
    bpc=CuBitsProbCircuit(root)
    for epoch in first_epoch:Int(CFG["top_epochs"])
        seconds=@elapsed train_stream_epoch!(bpc,data,seed,epoch)
        dev=full_score(bpc,data,"dev")
        score=Float64(dev["bpt"])
        if score<best-1e-4
            best=score;bestep=epoch;stale=0;save_model(bestfile,root)
        else
            stale+=1
        end
        save_model(last,root)
        state=Dict("arm"=>arm,"seed"=>seed,"last_epoch"=>epoch,"best_epoch"=>bestep,"best_bpt"=>best,
            "stale"=>stale,"dev"=>dev,"seconds"=>seconds,"heads_per_position"=>hp)
        atomic_dump(statefile,state);emit(joinpath(folder,"progress.jsonl"),state)
        if epoch>=Int(CFG["top_min_epochs"]) && stale>=Int(CFG["top_patience"]);break;end
    end
    chosen=read_mhpc(bestfile)[1]
    check=validate_top(chosen,block_evidence(data,"dev",0,min(8,Int(data.n("dev")))))
    atomic_dump(joinpath(folder,"candidate.json"),Dict("arm"=>arm,"seed"=>seed,"best_epoch"=>bestep,
        "best_dev_bpt"=>best,"checkpoint"=>bestfile,"checks"=>check,"model_stats"=>model_stats([chosen]),
        "test_used_for_selection"=>false,"top_initializations_only"=>true))
    write(joinpath(folder,"DONE"),"verified\n")
end
main(parse(Int,ARGS[1]))
