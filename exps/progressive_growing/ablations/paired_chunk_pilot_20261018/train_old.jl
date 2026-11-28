include(joinpath(ENV["PAIR_EXP"],"common.jl"))
include(joinpath(EXP,"work/old/pg.jl"))
Random.seed!(SEED); CUDA.seed!(SEED)
tr=loadarr("train_tokens"); dv=loadarr("dev_tokens")
trf=loadarr("train_tokenfeat",Float32); dvf=loadarr("dev_tokenfeat",Float32)
tl=loadarr("old_train_labels"); dl=loadarr("old_dev_labels")
out=joinpath(EXP,"old_progress.jsonl")
for pos in 1:32, cid in 1:8
    id=(pos-1)*8+cid
    Random.seed!(SEED+id); CUDA.seed!(SEED+id)
    ti=findall(tl[:,pos].==cid); di=findall(dl[:,pos].==cid)
    @assert !isempty(ti)
    nh=min(4,length(ti))
    path=joinpath(pwd(),"temp/temp_wikitext/final_pcs/old",string(id),"final_pc_$(nh).jpc")
    if !isfile(path)
        progressive_growing("wikitext",tr[ti,pos:pos],trf[ti,pos,:],dv[di,pos:pos],dvf[di,pos,:],
            id,"old";num_init_clusters=2,num_final_clusters=4,num_latents=2,
            max_grow_frac=0.4,batch_size=256,prune_threshold=1e-4,wikitext_num_cats=50368)
    end
    pcs=read_mhpc(path); @assert length(pcs)==nh
    if id==1
        validate_heads(pcs,tr[ti,pos:pos],out)
    end
    emit(out,Dict("kind"=>"trained","task"=>id,"position"=>pos,"cid"=>cid,
        "train_chunks"=>length(ti),"dev_chunks"=>length(di),"checkpoint"=>path,"model_stats"=>model_stats(pcs)))
    pcs=nothing;GC.gc();CUDA.reclaim()
end
