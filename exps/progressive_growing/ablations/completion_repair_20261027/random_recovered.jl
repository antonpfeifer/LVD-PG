include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/completion_repair_20261027/common_random.jl")
const RESTART=parse(Int,ARGS[1])
const SMOKE=get(ENV,"FIXED_SMOKE","0")=="1"
seed=20261022+1000*RESTART
Random.seed!(seed);CUDA.seed!(seed)
out=joinpath(EXP,SMOKE ? "smoke_random" : "random","seed$(seed)");mkpath(out)
if !isfile(joinpath(out,"DONE"))
    m=DATA.metadata();v=Int(m["vocab_size"]);pad=Int(m["pad_token_id"])
    trn=Int32.(host(DATA.raw("train",0,SMOKE ? 256 : 0)))
    val=Int32.(host(DATA.raw("test",0,SMOKE ? 32 : 0)))
    _,va=sample_ids(size(trn,1),size(val,1))
    val=val[va,:]
    if SMOKE
        edges=[(p,p+1) for p in 1:size(trn,2)-1]
    else
        e=Int.(host(DATA.raw_tree()));edges=[(e[i,1],e[i,2]) for i in axes(e,1)]
    end
    hidden=SMOKE ? 2 : 128
    function leaf(pos;num_hidden_cats)
        [begin
            p=rand(Float32,v).+0.01f0;p./=sum(p)
            PlainInputNode(pos,Categorical(log.(p)))
        end for _ in 1:hidden]
    end
    function edge(a,b;num_hidden_cats)
        p=rand(Float32,hidden,hidden).+0.01f0
        p./sum(p;dims=2)
    end
    root=customized_hclt(edges,hidden;get_leaf_pcs=leaf,get_edge_params=edge,parameterize_leaf_edge=true)
    root.params.=log.(rand(Float32,length(root.params)).+0.01f0)
    lp=Float64.(root.params);root.params.-=Float32(log(sum(exp.(lp))))
    if !isfile(joinpath(out,"state.json"))
        atomic_pc(joinpath(out,"initial.jpc.gz"),[root])
    end
    emit(joinpath(out,"protocol.jsonl"),Dict("kind"=>"protocol","seed"=>seed,"hidden_states"=>hidden,
        "teacher_features"=>false,"teacher_sentence_groups"=>false,"teacher_token_labels"=>false,
        "initialization"=>"independent random positive categorical and transition parameters",
        "topology"=>"raw-token mutual-information tree, training sample only","growing"=>false,"pruning"=>false,
        "n_train"=>size(trn,1),"n_validation_monitor"=>size(val,1)))
    best=train_native(root,trn,val,pad,v,out;epochs=SMOKE ? 1 : 50,seed=seed)
    score=summarize(native_ll(CuBitsProbCircuit(best),cu(masked(val,pad,v))),val,pad,v)
    write(joinpath(out,"result.json"),String(JSON.dumps(score)))
    write(joinpath(out,"DONE"),"complete\n")
end
