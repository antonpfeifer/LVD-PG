using PyCall, CUDA, ProbabilisticCircuits, VariationalJuice, Random, Statistics, Printf
const EXP=ENV["HMM_PG_EXP"]
const SOURCE=joinpath(dirname(EXP),"lvd_original_reproduction_20261018")
pushfirst!(PyVector(pyimport("sys")["path"]),EXP)
const IOH=pyimport("io_hmm")
const NP=pyimport("numpy")
const JSON=pyimport("json")
const SEED=20261018
const BATCH=256
const TARGET=256
mkpath(ENV["HMM_PG_WORK"])
include(joinpath(EXP,"engine","parallel_PG.jl"))

jsonread(path)=pycall(JSON.loads,PyAny,read(path,String))
dump(path,row)=IOH.dump(path,row)
function emit(row)
    row["pruning"]=false
    text=String(JSON.dumps(row));println(text);flush(stdout)
    open(joinpath(EXP,"progress.jsonl"),"a") do io;println(io,text);end
end
function save_pc(path,pcs)
    mkpath(dirname(path));temporary=path*".tmp.jpc"
    write_mhpc(temporary,pcs);mv(temporary,path;force=true)
end

function build_hmm(;h=128,length=32)
    ep,ap,pp=IOH.baseline()
    e=Float32.(Array(ep));a=Float32.(Array(ap));pi=Float32.(Array(pp))
    pi=pi[1:h];pi./=sum(pi)
    next=ProbCircuit[]
    for t in length:-1:1
        current=ProbCircuit[]
        for state in 1:h
            leaf=PlainInputNode(t,Categorical(log.(e[t,:,state])))
            if t==length
                push!(current,leaf)
            else
                weights=a[t,state,1:h];weights./=sum(weights)
                tail=summate(next...);tail.params.=log.(weights)
                push!(current,multiply(leaf,tail))
            end
        end
        next=current
    end
    # The historical pruning/growing API expects sum roots over products.
    heads=ProbCircuit[summate(n) for n in next]
    heads,pi
end

function mix_root(pcs,weights)
    root=summate(pcs...)
    w=Float64.(weights);@assert all(>(0),w)
    root.params.=Float32.(log.(w./sum(w)))
    root
end

function root_normalization(root,nvars)
    evidence=fill!(Matrix{Union{Missing,Int32}}(undef,1,nvars),missing)
    m=CuMultiHeadBitsProbCircuit(ProbCircuit[root])
    error=maximum(abs.(Array(loglikelihoods(m,cu(evidence),nothing;batch_size=1))))
    @assert error<0.01 "Grown PC is not normalized"
    error
end

function cpu_ll(root,data)
    memo=IdDict{ProbCircuit,Vector{Float64}}()
    function rec(n)
        get!(memo,n) do
            if isinput(n)
                [ismissing(v) ? log(sum(exp.(Float64.(dist(n).logps)))) : Float64(dist(n).logps[Int(v)+1]) for v in data[:,randvar(n)]]
            elseif ismul(n)
                reduce(+,map(rec,inputs(n)))
            else
                vals=hcat(map(rec,inputs(n))...).+reshape(Float64.(n.params),1,:)
                [begin m=maximum(vals[i,:]);m+log(sum(exp.(vals[i,:].-m))) end for i in axes(vals,1)]
            end
        end
    end
    rec(root)
end

function evaluate(root,split)
    spec=jsonread(joinpath(SOURCE,"data","manifest.json"))
    n=Int(spec["splits"][split]["windows"])
    m=CuMultiHeadBitsProbCircuit(ProbCircuit[root])
    conditional=Vector{Float64}(undef,n);joint=similar(conditional)
    for start in 0:BATCH:n-1
        stop=min(start+BATCH,n)
        raw=Int32.(Array(IOH.window_block(split,start,stop)))
        observed=cu(raw)
        full=Float64.(vec(Array(loglikelihoods(m,observed,nothing;batch_size=stop-start))))
        prefix=Array{Union{Missing,Int32}}(raw);prefix[:,end].=missing
        gp=cu(prefix)
        pre=Float64.(vec(Array(loglikelihoods(m,gp,nothing;batch_size=stop-start))))
        @assert all(isfinite,full) && all(isfinite,pre)
        joint[start+1:stop].=full;conditional[start+1:stop].=full.-pre
        CUDA.unsafe_free!(observed);CUDA.unsafe_free!(gp)
        if start%(BATCH*200)==0;println("evaluate $split $(stop)/$n");flush(stdout);GC.gc(false);end
    end
    # Python math.fsum independently aggregates the Float64 per-example values.
    pymath=pyimport("math")
    pycall(IOH.metric,PyAny,pymath.fsum(conditional),pymath.fsum(joint),n)
end

function consider_best(root,validation,heads,phase,path)
    bestfile=joinpath(EXP,"best.json")
    if !isfile(bestfile) || validation["conditional_ppl"]<jsonread(bestfile)["validation"]["conditional_ppl"]
        save_pc(path,ProbCircuit[root])
        dump(bestfile,Dict("checkpoint"=>path,"heads"=>heads,"phase"=>phase,"validation"=>validation))
    end
end

function phase_callback(pcs,labels,iteration)
    nh=length(pcs)
    counts=Float64.(Array(NP.bincount(Int.(labels).-1;minlength=nh))).+0.001
    root=mix_root(pcs,counts)
    norm=root_normalization(root,32)
    validation=evaluate(root,"valid")
    parent=joinpath(EXP,"checkpoints");mkpath(parent)
    # A repeated callback must never overwrite files referenced by the previous
    # committed pointer while it is still writing the new model/labels pair.
    directory=mktempdir(parent;prefix="heads$(nh)_",cleanup=false)
    save_pc(joinpath(directory,"heads.jpc"),pcs)
    NP.save(joinpath(directory,"labels.npy"),Int32.(labels))
    # Commit the continuation pointer only after both artifacts are complete.
    dump(joinpath(EXP,"continuation.json"),Dict("directory"=>directory,"heads"=>nh,"phase_finished"=>true,"pruning"=>false))
    consider_best(root,validation,nh,"pg",joinpath(directory,"selected_root.jpc"))
    emit(Dict("stage"=>"pg_phase","heads"=>nh,"iteration"=>iteration,"validation"=>validation,"normalization_error"=>norm))
    Random.seed!(SEED+nh);CUDA.seed!(SEED+nh)
    GC.gc();CUDA.reclaim()
end

function phase_probe(pcs,labels,point)
    counts=Float64.(Array(NP.bincount(Int.(labels).-1;minlength=length(pcs)))).+0.001
    root=mix_root(pcs,counts)
    emit(Dict("stage"=>"pg_probe","point"=>point,"heads"=>length(pcs),
        "validation"=>evaluate(root,"valid")))
    GC.gc();CUDA.reclaim()
end

function smoke()
    Random.seed!(SEED);CUDA.seed!(SEED)
    pcs,pi=build_hmm(h=2,length=3)
    offset=Int(IOH.smoke_start())
    raw=Int32.(Array(IOH.window_block("train",offset,offset+64)))[:,1:3]
    root=mix_root(pcs,pi)
    expected=cpu_ll(root,raw)
    actual=Float64.(vec(Array(loglikelihoods(CuMultiHeadBitsProbCircuit(ProbCircuit[root]),cu(raw),nothing;batch_size=16))))
    @assert maximum(abs.(actual.-expected))<0.005
    @assert maximum(raw)>255
    feat=Float32.(Array(IOH.feature_block(offset,offset+64)))
    labels=Int.(Array(IOH.initial_labels()))[offset+1:offset+64].%2 .+1
    ENV["PG_PHASE_EPOCHS"]="1"
    checks=Dict[]
    callback=(p,z,i)->begin
        r=mix_root(p,ones(length(p)))
        norm=root_normalization(r,3)
        ref=cpu_ll(r,raw[1:8,:])
        obs=Float64.(vec(Array(loglikelihoods(CuMultiHeadBitsProbCircuit(ProbCircuit[r]),cu(raw[1:8,:]),nothing;batch_size=8))))
        err=maximum(abs.(ref.-obs));@assert err<0.01
        push!(checks,Dict("heads"=>length(p),"normalization_error"=>norm,"cpu_gpu_error"=>err))
    end
    final,z=progressive_growing("wikitext",raw,feat,zeros(Int32,0,3),zeros(Float32,0,768),1,"smoke";
        num_init_clusters=2,num_final_clusters=4,num_latents=2,batch_size=16,
        prune_threshold=1e-4,wikitext_num_cats=33278,initial_pcs=pcs,initial_labels=labels,on_phase=callback)
    @assert length(final)==4 && all(x->1<=x<=4,z)
    dump(joinpath(EXP,"SMOKE.json"),Dict("passed"=>true,"original_pg_phases"=>checks,
         "full_vocabulary"=>33278,"max_observed_word_id"=>maximum(raw)))
    println("Original PG smoke passed");flush(stdout)
end

function train()
    identity=pycall(IOH.input_identity,PyAny)
    identityfile=joinpath(EXP,"input_identity.json")
    if isfile(identityfile)
        @assert jsonread(identityfile)==identity "Changed input identity"
    else
        dump(identityfile,identity)
    end
    Random.seed!(SEED);CUDA.seed!(SEED)
    continuation=joinpath(EXP,"continuation.json")
    resumed=isfile(continuation)
    if resumed
        meta=jsonread(continuation);directory=String(meta["directory"])
        if !(isfile(joinpath(directory,"heads.jpc")) && isfile(joinpath(directory,"labels.npy")))
            emit(Dict("stage"=>"checkpoint_unavailable","restart"=>"original_hmm",
                "directory"=>directory))
            resumed=false
        end
    end
    if resumed
        meta=jsonread(continuation);directory=String(meta["directory"])
        @assert get(meta,"pruning",true)==false "Cannot resume a pruned checkpoint in the no-pruning experiment"
        pcs=read_mhpc(joinpath(directory,"heads.jpc"))
        labels=Int.(Array(NP.load(joinpath(directory,"labels.npy"))))
    else
        pcs,pi=build_hmm()
        root=mix_root(pcs,pi)
        raw=Int32.(Array(IOH.window_block("train",0,8)))
        reference=Float64.(Array(IOH.reference_scores(raw)))
        m=CuMultiHeadBitsProbCircuit(ProbCircuit[root])
        full=Float64.(vec(Array(loglikelihoods(m,cu(raw),nothing;batch_size=8))))
        prefix=Array{Union{Missing,Int32}}(raw);prefix[:,end].=missing
        pre=Float64.(vec(Array(loglikelihoods(m,cu(prefix),nothing;batch_size=8))))
        joint_error=maximum(abs.(full.-vec(sum(reference;dims=2))))
        cond_error=maximum(abs.(full.-pre.-reference[:,end]))
        @assert joint_error<0.02 && cond_error<0.02 "HMM-to-PC conversion changed likelihood"
        dump(joinpath(EXP,"conversion_checks.json"),Dict("joint_error"=>joint_error,"conditional_error"=>cond_error))
        validation=evaluate(root,"valid")
        baseline=jsonread(joinpath(SOURCE,"results/lvd_h128_seed20261018/final.json"))
        @assert abs(validation["conditional_ppl"]-baseline["primary_final_schedule"]["validation"]["conditional_ppl"])<0.1
        consider_best(root,validation,128,"baseline",joinpath(EXP,"checkpoints","baseline.jpc"))
        labels=Int.(Array(IOH.initial_labels()))
        emit(Dict("stage"=>"converted_baseline","heads"=>128,"validation"=>validation))
    end
    data=Int32.(Array(IOH.train_windows()))
    features=Float32.(Array(IOH.full_suffix_features()))
    ENV["PG_PHASE_EPOCHS"]="10"
    heads,z=progressive_growing("wikitext",data,features,zeros(Int32,0,32),zeros(Float32,0,768),1,"hmm";
        num_init_clusters=length(pcs),num_final_clusters=TARGET,num_latents=128,batch_size=BATCH,
        prune_threshold=1e-4,wikitext_num_cats=33278,initial_pcs=pcs,initial_labels=labels,
        on_phase=phase_callback,on_probe=phase_probe,skip_first_training=resumed)
    @assert length(heads)==TARGET
    counts=Float64.(Array(NP.bincount(Int.(z).-1;minlength=TARGET))).+0.001
    root=mix_root(heads,counts)
    # Ordinary observed-word EM after conditional PG, as in the original LVD
    # pipeline. This marginalizes all heads and needs no teacher at inference.
    polishfile=joinpath(EXP,"polish.json")
    start=0
    if isfile(polishfile)
        meta=jsonread(polishfile);root=read_mhpc(String(meta["checkpoint"]))[1];start=Int(meta["epoch"])
    end
    gpu=cu(data)
    for epoch in start+1:10
        Random.seed!(SEED+10000+epoch);CUDA.seed!(SEED+10000+epoch)
        m=CuBitsProbCircuit(root)
        inertia=epoch<=5 ? 0.9 : 0.99
        mini_batch_em_with_reg(m,gpu,1;batch_size=BATCH,param_inertia=inertia,param_inertia_end=inertia,
            pseudocount=0.001,soft_reg=0.0,soft_reg_width=1,ent_reg=0.0,verbose=true)
        update_parameters(m)
        root_normalization(root,32)
        validation=evaluate(root,"valid")
        path=joinpath(EXP,"checkpoints","polish$(epoch).jpc")
        save_pc(path,ProbCircuit[root])
        consider_best(root,validation,TARGET,"polish$(epoch)",path*".selected.jpc")
        dump(polishfile,Dict("epoch"=>epoch,"checkpoint"=>path))
        emit(Dict("stage"=>"marginal_em","epoch"=>epoch,"heads"=>TARGET,"validation"=>validation))
        GC.gc();CUDA.reclaim()
    end
    CUDA.unsafe_free!(gpu)
    best=jsonread(joinpath(EXP,"best.json"))
    write(joinpath(EXP,"TRAINING_FINISHED"),"models selected with validation only\n")
    finalvalidation=evaluate(root,"valid");finaltest=evaluate(root,"test")
    selected=read_mhpc(String(best["checkpoint"]))[1]
    selectedtest=evaluate(selected,"test")
    dump(joinpath(EXP,"final.json"),Dict("primary_final"=>Dict("heads"=>TARGET,"validation"=>finalvalidation,"test"=>finaltest),
        "secondary_validation_selected"=>merge(best,Dict("test"=>selectedtest)),
        "method"=>"Original parallel_PG.jl EM/relabel/select/flow-grow/recluster on converted HMM heads; pruning disabled",
        "pruning"=>false,
        "architecture"=>"General PC; 256 conditional full-suffix heads, not 256 HMM states at every position",
        "comparison_limit"=>"Additional training and capacity confound comparison with old HMM baselines"))
    emit(Dict("stage"=>"complete","heads"=>TARGET,"test"=>finaltest))
end

if "--smoke" in ARGS
    smoke()
elseif !isfile(joinpath(EXP,"final.json"))
    @assert isfile(joinpath(EXP,"SMOKE.json"))
    train()
end
