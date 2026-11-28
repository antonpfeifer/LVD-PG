include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
include(joinpath(EXP,"top_core.jl"))
include(joinpath(EXP,"compile_model.jl"))
function main(task)
    arm=String(CFG["arms"][task+1]);folder=joinpath(EXP,"results",arm);mkpath(folder)
    isfile(joinpath(folder,"DONE")) && return
    candidates=[]
    for seed in CFG["top_seeds"]
        base=joinpath(EXP,"tops",arm,"seed$(seed)");@assert isfile(joinpath(base,"DONE"))
        push!(candidates,pycall(JSONMOD.loads,PyAny,read(joinpath(base,"candidate.json"),String)))
    end
    order=sortperm([Float64(c["best_dev_bpt"]) for c in candidates])
    selected=candidates[first(order)];root=read_mhpc(String(selected["checkpoint"]))[1]
    data=pycall(RI.Evidence,PyObject,arm)
    validate_top(root,block_evidence(data,"dev",0,min(8,Int(data.n("dev")))))
    bpc=CuBitsProbCircuit(root)
    # Test is scored only after epoch and seed selection are fixed on development.
    for split in ["dev","train","test"]
        rawpath=joinpath(folder,split*"_raw.npy")
        full_score(bpc,data,split;save_path=rawpath)
        n=Int(data.n(split));bg=Vector{Float64}(undef,n)
        for start in 0:8192:n-1
            stop=min(start+8192,n)
            bg[start+1:stop].=Float64.(Array(data.backoff_ll(split,start,stop)))
        end
        NPY.save(joinpath(folder,split*"_backoff.npy"),bg)
    end
    RI.finalize_scores(arm,selected)
    # Compose the hierarchy algebraically into a single ordinary token-ID PC.
    compiled=compile_token_model(arm,String(selected["checkpoint"]),data)
    save_model(joinpath(folder,"reference_token_ids.jpc"),compiled)
    atomic_dump(joinpath(folder,"inference.json"),Dict("model"=>joinpath(folder,"reference_token_ids.jpc"),
        "vocabulary"=>VOCAB,"normal_token_ids"=>true,"missing_values"=>"Julia missing, never byte reduction",
        "bert_needed_for_inference"=>false,"primary_model"=>"raw progressive-growing reference",
        "backoff_calibration"=>"optional scalar mixture recorded separately in final.json",
        "model_stats"=>model_stats([compiled])))
    write(joinpath(folder,"DONE"),"verified\n")
end
main(parse(Int,ARGS[1]))
