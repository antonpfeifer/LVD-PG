include(joinpath(ENV["FIXED_EXP"],"common_lvd_priority.jl"))
shard=parse(Int,ARGS[1])
trn=Int32.(host(DATA.raw("train")));val=Int32.(host(DATA.raw("test")))
ti,vi=sample_ids(size(trn,1),size(val,1))
trn=trn[ti,:];val=val[vi,:]
mkpath(joinpath(EXP,"evidence"))
if shard==0
    NP.save(joinpath(EXP,"evidence","train_ids.npy"),ti.-1)
    NP.save(joinpath(EXP,"evidence","validation_ids.npy"),vi.-1)
end
m=DATA.metadata();v=Int(m["vocab_size"]);pad=Int(m["pad_token_id"])
gt=cu(masked(trn,pad,v));gv=cu(masked(val,pad,v))
for cid in shard*10+1:min(200,(shard+1)*10)
    path=joinpath(EXP,"evidence","cid$(cid).npz")
    isfile(path) && continue
    dir=joinpath(EXP,"lvd",string(cid))
    @assert isfile(joinpath(dir,"DONE")) "Incomplete required component $(cid)"
    root=read_mhpc(checkpoint_path(dir,"token"))[1]
    bpc=CuBitsProbCircuit(root)
    trll=native_ll(bpc,gt;batch=32);valll=native_ll(bpc,gv;batch=32)
    @assert all(isfinite,trll) && all(isfinite,valll)
    temporary=path*".pending.npz"
    NPZ.npzwrite(temporary,Dict("train"=>trll,"validation"=>valll))
    mv(temporary,path;force=true)
    emit(joinpath(EXP,"evidence","progress_$(shard).jsonl"),Dict("cid"=>cid,"train"=>summarize(trll,trn,pad,v),"validation"=>summarize(valll,val,pad,v)))
    root=bpc=nothing;GC.gc();CUDA.reclaim()
end
