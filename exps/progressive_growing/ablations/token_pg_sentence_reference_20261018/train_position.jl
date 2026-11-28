include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
const TASK_ID=parse(Int,ARGS[1])
const ARM=String(CFG["arms"][TASK_ID÷50+1])
const POS=TASK_ID%50+1
const WORK=joinpath(EXP,"models",ARM,@sprintf("pos%02d",POS))
mkpath(WORK);ENV["TOKEN_PG_WORK"]=WORK
include(joinpath(EXP,"engine/pg.jl"))
function main()
    @assert isfile(joinpath(EXP,"READY_SMOKE"))
    @assert isfile(joinpath(EXP,"READY_ANNOTATION_"*ARM))
    marker=joinpath(WORK,"READY")
    isfile(marker) && return
    meta=pycall(RI.position_meta,PyAny,ARM,POS)
    counts=Int.(meta["counts"]);records=[]
    for cid0 in 0:length(counts)-1
        counts[cid0+1]==0 && continue
        cid=cid0+1;nh=min(Int(CFG["final_heads"]),counts[cid])
        seed=Int(CFG["seed"])+POS*4096+cid
        Random.seed!(seed);CUDA.seed!(seed);ENV["LOW_SEED"]=string(seed)
        ENV["LOW_EPOCHS"]=string(CFG["low_epochs"])
        token_py,feat_py=RI.position_inputs(ARM,POS,cid0)
        data=Int32.(Array(token_py));features=Float32.(Array(feat_py))
        @assert size(data,1)==counts[cid] && size(data,2)==1
        @assert minimum(data)>=0 && maximum(data)<VOCAB
        path=joinpath(WORK,"temp/temp_wikitext/final_pcs/ref",string(cid),"final_pc_$(nh).jpc")
        if !isfile(path)
            progressive_growing("wikitext",data,features,zeros(Int32,0,1),zeros(Float32,0,size(features,2)),
                cid,"ref";num_init_clusters=Int(CFG["initial_heads"]),num_final_clusters=Int(CFG["final_heads"]),
                num_latents=Int(CFG["low_latents"]),max_grow_frac=0.4,batch_size=Int(CFG["low_batch"]),
                prune_threshold=Float64(CFG["prune_threshold"]),wikitext_num_cats=VOCAB)
        end
        pcs=read_mhpc(path);@assert length(pcs)==nh
        check=validate_heads(pcs,data)
        sha=open(path) do io;bytes2hex(sha256(io));end
        row=Dict("arm"=>ARM,"position"=>POS,"cid"=>cid,"n_train"=>counts[cid],"heads"=>nh,
            "seed"=>seed,"checkpoint"=>path,"sha256"=>sha,"checks"=>check,"model_stats"=>model_stats(pcs))
        push!(records,row);atomic_dump(joinpath(WORK,"cid$(cid).json"),row)
        emit(joinpath(WORK,"progress.jsonl"),row)
        token_py=feat_py=data=features=pcs=nothing;GC.gc();CUDA.reclaim()
    end
    @assert length(records)==count(>(0),counts)
    atomic_dump(joinpath(WORK,"manifest.json"),Dict("arm"=>ARM,"position"=>POS,"groups"=>records,
        "all_nonempty_groups_complete"=>true,"heads"=>sum(r["heads"] for r in records)))
    write(marker,"verified\n")
end
main()
