include(joinpath(ENV["FIXED_EXP"],"common_lvd_priority.jl"))
include(joinpath(EXP,"reference_helpers.jl"))
const SHARD=parse(Int,ARGS[1])
const SMOKE=get(ENV,"FIXED_SMOKE","0")=="1"
for cid in (SMOKE ? [61] : collect(SHARD*10+1:min(200,(SHARD+1)*10)))
    out=joinpath(EXP,SMOKE ? "smoke_lvd_priority_20261025" : "lvd",string(cid));mkpath(out)
    isfile(joinpath(out,"DONE")) && continue
    seed=20261022+cid;Random.seed!(seed);CUDA.seed!(seed)
    trn=Int32.(host(DATA.raw("train",cid)))
    val=Int32.(host(DATA.raw("test",cid)))
    m=DATA.metadata();v=Int(m["vocab_size"]);pad=Int(m["pad_token_id"])
    z,h=DATA.labels(cid,out);z=Int32.(host(z));h=Int.(host(h))
    k=min(800,size(trn,1))
    if SMOKE
        selected=reduce(vcat,[findall(h.==i)[1:min(64,sum(h.==i))] for i in 1:min(4,size(trn,1))])
        trn=trn[selected,:];z=z[selected,:];h=h[selected]
        val=val[1:min(32,size(val,1)),:]
    end
    heads=min(4,size(trn,1))
    clusterfile=checkpoint_path(out,"cluster")
    tokenfile=checkpoint_path(out,"token_init")
    if !isfile(clusterfile)
        pieces=[z[h.==i,:] for i in 1:heads]
        @assert all(x->size(x,1)>0,pieces)
        pcs=joined_hclt(pieces,16;num_cats=k,input_type=Categorical)[1:heads]
        init_parameters(pcs;perturbation=0.4)
        mh=CuMultiHeadBitsProbCircuit(pcs)
        mask=zeros(Float32,length(h),heads)
        for i in eachindex(h);mask[i,h[i]]=1;end
        mini_batch_em_for_multihead_pc(mh,cu(z),cu(mask),SMOKE ? 1 : 50;
            batch_size=min(256,size(z,1)),pseudocount=0.1,soft_reg=0.0,soft_reg_width=3,
            param_inertia=0.9,param_inertia_end=0.99)
        update_parameters(mh);atomic_pc(clusterfile,pcs)
        mh=nothing;GC.gc();CUDA.reclaim()
    else
        pcs=read_mhpc(clusterfile)
    end
    if !isfile(tokenfile)
        # Merge each teacher-cluster emission table into the HCLT leaves,
        # one position at a time. Every original token ID remains explicit.
        native=deepcopy(pcs)
        for pos in axes(z,2)
            phi=Float32.(host(DATA.phi(trn,z,pos,k)))
            seen=IdDict{ProbCircuit,Bool}()
            for pc in native
                foreach(pc) do n
                    haskey(seen,n) && return
                    seen[n]=true
                    if isinput(n) && randvar(n)==pos
                        probs=vec(transpose(exp.(dist(n).logps))*phi)
                        probs=max.(probs,1f-30);probs./=sum(probs)
                        n.dist=Categorical(log.(probs))
                    end
                end
            end
            phi=nothing;GC.gc()
        end
        atomic_pc(tokenfile,native)
    else
        native=read_mhpc(tokenfile)
    end
    # This fixed mixture is the native-token model. Latent head assignments
    # are marginalized during fine-tuning; no teacher is used for scoring.
    root=summate(native)
    counts=[sum(h.==i) for i in 1:heads]
    root.params.=Float32.(log.((counts.+0.1)./(sum(counts)+0.1*heads)))
    emit(joinpath(out,"protocol.jsonl"),Dict("kind"=>"protocol","teacher"=>String(m["model_name"]),
        "seed"=>seed,"heads"=>heads,"hidden_states"=>16,"token_clusters"=>k,
        "growing"=>false,"pruning"=>false,"n_train"=>size(trn,1),"n_validation"=>size(val,1)))
    # Empty validation groups use a deterministic training monitor only.
    monitor=isempty(val) ? trn[1:min(128,size(trn,1)),:] : val
    best=train_native(root,trn,monitor,pad,v,out;epochs=SMOKE ? 1 : 50,seed=seed)
    # Save the complete inner-head mixture in one file for global inference.
    atomic_pc(joinpath(out,"token.jpc.gz"),[best])
    write(joinpath(out,"DONE"),"complete\n")
    trn=val=pcs=native=root=best=nothing;GC.gc();CUDA.reclaim()
end
