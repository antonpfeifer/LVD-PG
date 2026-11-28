include(joinpath(ENV["PAIR_EXP"],"common.jl"))
arm=ARGS[1]; @assert arm in ("cluster","direct")
include(joinpath(EXP,"work",arm,"pg.jl"))
Random.seed!(SEED);CUDA.seed!(SEED)
tr=loadarr("train_tokens");dv=loadarr("dev_tokens")
trf=loadarr("train_sentencefeat",Float32);dvf=loadarr("dev_sentencefeat",Float32)
tl=vec(loadarr("outer_train_labels"));dl=vec(loadarr("outer_dev_labels"))
out=joinpath(EXP,arm*"_progress.jsonl")
config=ProgressiveGrowingConfig(16,4,8,2,4,256,0.4,1f-4,1f0;
    em_epochs=parse(Int,get(ENV,"PILOT_EPOCHS","10")),em_pseudocount=0.1,
    early_stopping=false,use_direct_tokens=(arm=="direct"),use_restricted_vocab=false)
for cid in 1:4
    Random.seed!(SEED+cid);CUDA.seed!(SEED+cid)
    ti=findall(tl.==cid);di=findall(dl.==cid)
    tc=loadarr("cid$(cid)_train_token_labels");dc=loadarr("cid$(cid)_dev_token_labels")
    path=joinpath(pwd(),"token_models","$(cid).jpc")
    if !isfile(path)
        progressive_growing(;dataset_label="pilot",token_cids=Split(tc,dc),
            raw_data=Split(tr[ti,:],dv[di,:]),sentence_features=Split(trf[ti,:],dvf[di,:]),
            global_task_id=cid,task_identifier=arm,config=config,data_tag="pilot")
    end
    pcs=read_mhpc(path);@assert length(pcs)==4
    validate_heads(pcs,tr[ti,:],out)
    emit(out,Dict("kind"=>"trained","cid"=>cid,"arm"=>arm,"train_chunks"=>length(ti),
        "dev_chunks"=>length(di),"checkpoint"=>path,"model_stats"=>model_stats(pcs)))
    pcs=nothing;GC.gc();CUDA.reclaim()
end
