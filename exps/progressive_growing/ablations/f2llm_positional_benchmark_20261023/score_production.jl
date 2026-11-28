include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
include(joinpath(EXP,"production_top_functions.jl"))
function main()
    data_root=String(CFG["repository"])*"/exps/LVD_for_wikitext/data"
    temp_root=String(CFG["repository"])*"/exps/progressive_growing/temp"
    task=String(CFG["production_task"])
    ddir=String(CFG["data_source"])
    raw=Int32.(Array(NPY.load(joinpath(ddir,"data_train.npy"))))
    _,st,sv=load_sentence_cluster_cache(temp_root,"wikitext",200)
    @assert length(st)==size(raw,1)
    entries=collect_sentence_pcs(;temp_root,dataset="wikitext",task_identifier=task,num_sentence_clusters=200,
        num_final_clusters=4,sentence_trn_full=st,sentence_val_full=sv)
    @assert length(entries)==200
    function builder(k)
        (cid,pcs,w,_)=entries[k]
        build_token_pcs_for_cid(;temp_root,dataset="wikitext",cid,pcs,trn_weight_full=w,num_token_clusters=800,
            raw_full_trn=raw,sentence_trn_full=st,sentence_val_full=sv,num_positions=50,vocab_size=VOCAB,
            pad_token_id=Int(CFG["pad_id"]),token_emission_alpha=1f0,num_sentence_clusters=200)
    end
    # Use identical normalized original-token data and row ordering as the positional arm.
    dev=Int32.(Array(NPY.load(joinpath(EXP,"data/sentence/dev_tokens.npy"))))
    test=Int32.(Array(NPY.load(joinpath(EXP,"data/sentence/test_tokens.npy"))))
    pd,pt,dl,tl,h=build_sentence_top_pseudo_data(dev,test,entries,builder,Int(CFG["pad_id"]),VOCAB;ll_batch_size=32)
    root=read(String(CFG["production_top_checkpoint"]),ProbCircuit)
    bpc=CuBitsProbCircuit(root)
    # Independent soft-evidence CPU/GPU and normalized-mixture checks.
    sm=pd[1:8,:,:];g=cu(sm);gpu=Float64.(vec(Array(loglikelihoods_probcat(bpc,g;batch_size=8))))
    cpu=cpu_soft(root,sm);@assert maximum(abs.(gpu-cpu))<0.01
    CUDA.unsafe_free!(g)
    z=CUDA.zeros(Float32,2,1,h);norm=Float64.(Array(loglikelihoods_probcat(bpc,z;batch_size=2)))
    @assert maximum(abs.(norm))<0.01;CUDA.unsafe_free!(z)
    mkpath(joinpath(EXP,"scores"))
    for (split,ev,lens) in [("dev",pd,dl),("test",pt,tl)]
        @assert sum(lens)==Int(CFG["budgets"][split]);g=cu(ev)
        ll=Float64.(vec(Array(loglikelihoods_probcat(bpc,g;batch_size=256))))
        @assert all(isfinite,ll);NPY.save(joinpath(EXP,"scores","production_$(split)_ll.npy"),ll)
        CUDA.unsafe_free!(g)
    end
    atomic_dump(joinpath(EXP,"scores/production_checks.json"),Dict("heads"=>h,"top_stats"=>model_stats([root]),
        "normalization_max_log_error"=>maximum(abs.(norm)),"cpu_gpu_max_error"=>maximum(abs.(gpu-cpu)),
        "checkpoint"=>String(CFG["production_top_checkpoint"])))
    write(joinpath(EXP,"scores/PRODUCTION_DONE"),"verified\n")
end
main()
