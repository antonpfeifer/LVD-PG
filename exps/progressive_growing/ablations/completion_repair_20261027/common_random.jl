include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/completion_repair_20261027/epoch_budget.jl")
using CUDA, ProbabilisticCircuits, VariationalJuice
using PyCall, NPZ, Random, Statistics, SHA, Printf
const REPO = ENV["BASE_PATH"]
const EXP = ENV["FIXED_EXP"]
pushfirst!(PyVector(pyimport("sys")["path"]), EXP)
pushfirst!(PyVector(pyimport("sys")["path"]), joinpath(REPO,"exps/progressive_growing/src"))
const DATA = pyimport("data")
const JSON = pyimport("json")
const NP = pyimport("numpy")
host(x::PyObject)=Array(PyArray(x))
host(x::AbstractArray)=Array(x)

function emit(path,row)
    encoded=String(JSON.dumps(row;default=py"lambda x: x.tolist()"))
    open(path,"a") do io; println(io,encoded); end
    println(encoded);flush(stdout)
end
function checkpoint_path(folder,name)
    compressed=joinpath(folder,name*".jpc.gz")
    plain=joinpath(folder,name*".jpc")
    isfile(compressed) ? compressed : (isfile(plain) ? plain : compressed)
end
function atomic_pc(path,pcs)
    if endswith(path,".gz")
        temporary=path*".pending.jpc.gz"
        buffer=IOBuffer()
        write(buffer,summate(pcs...),ProbabilisticCircuits.JpcFormat())
        payload=take!(buffer)
        open(temporary,"w") do io
            zipped=ProbabilisticCircuits.GzipCompressorStream(io;level=1)
            try
                write(zipped,payload)
            finally
                close(zipped)
            end
        end
    else
        temporary=path*".pending.jpc"
        write_mhpc(temporary,pcs)
    end
    mv(temporary,path;force=true)
end
function masked(raw,pad,v)
    out=Array{Union{Missing,Int32}}(undef,size(raw))
    for i in eachindex(raw)
        x=raw[i];out[i]=(x==pad || x<0 || x>=v) ? missing : Int32(x)
    end
    out
end
function native_ll(bpc,data;batch=256)
    isempty(data) && return Float64[]
    ll=Float64.(vec(Array(loglikelihoods(bpc,data;batch_size=min(batch,size(data,1))))))
    @assert all(isfinite,ll)
    ll
end
function summarize(ll,raw,pad,v)
    n=sum((raw.!=pad).&(raw.>=0).&(raw.<v))
    total=sum(ll)
    Dict("n_sentences"=>size(raw,1),"n_tokens"=>n,"sum_loglikelihood"=>total,
         "bpt"=>(n>0 ? -total/log(2.0)/n : nothing),"ppl"=>(n>0 ? exp(-total/n) : nothing))
end
function stats(root)
    nodes=IdDict{ProbCircuit,Bool}()
    foreach(root) do n;nodes[n]=true;end
    Dict("nodes"=>length(nodes),"edges"=>sum(length(inputs(n)) for n in keys(nodes) if !isinput(n)),
         "leaf_parameters"=>sum(length(dist(n).logps) for n in keys(nodes) if isinput(n)))
end
function cpu_ll(root,raw,pad,v)
    memo=IdDict{ProbCircuit,Vector{Float64}}()
    function rec(n)
        get!(memo,n) do
            if isinput(n)
                lp=Float64.(dist(n).logps)
                @assert length(lp)==v
                @assert abs(sum(exp.(lp))-1)<0.001
                [x==pad || x<0 || x>=v ? 0.0 : lp[x+1] for x in raw[:,randvar(n)]]
            elseif ismul(n)
                reduce(+,map(rec,inputs(n)))
            else
                terms=hcat(map(rec,inputs(n))...).+reshape(Float64.(n.params),1,:)
                m=maximum(terms;dims=2)
                vec(m.+log.(sum(exp.(terms.-m);dims=2)))
            end
        end
    end
    rec(root)
end
function validate(root,raw,pad,v,out)
    rows=raw[1:min(8,size(raw,1)),:]
    bpc=CuBitsProbCircuit(root)
    gpu=cu(masked(rows,pad,v))
    observed=native_ll(bpc,gpu;batch=8)
    expected=cpu_ll(root,rows,pad,v)
    err=maximum(abs.(observed.-expected))
    @assert err<0.02 "CPU/GPU native-token likelihood disagreement"
    # A concrete Union array is required by CUDA for missing evidence.
    absent=cu(masked(fill(Int32(pad),2,size(raw,2)),pad,v))
    normerr=maximum(abs.(native_ll(bpc,absent;batch=2)))
    @assert normerr<0.02 "Marginal probability is not one"
    emit(out,Dict("kind"=>"validation","cpu_gpu_max_error"=>err,"normalization_max_log_error"=>normerr,"stats"=>stats(root)))
    bpc=gpu=absent=nothing;GC.gc();CUDA.reclaim()
end

function train_native(root,trn,val,pad,v,outdir;epochs=50,seed=0)
    mkpath(outdir);log=joinpath(outdir,"progress.jsonl")
    statefile=joinpath(outdir,"state.json")
    epoch0=0;best=Inf;stale=0
    if isfile(statefile)
        state=JSON.loads(read(statefile,String))
        epoch0=Int(state["epoch"]);best=Float64(state["best_bpt"]);stale=Int(state["stale"])
        root=read_mhpc(checkpoint_path(outdir,"last"))[1]
    end
    before=stats(root)
    validate(root,trn,pad,v,log)
    bpc=CuBitsProbCircuit(root)
    train_gpu=cu(masked(trn,pad,v));val_gpu=cu(masked(val,pad,v))
    if epoch0==0
        score=summarize(native_ll(bpc,val_gpu),val,pad,v)
        best=score["bpt"]
        atomic_pc(joinpath(outdir,"best.jpc.gz"),[root])
        emit(log,Dict("kind"=>"epoch","epoch"=>0,"validation"=>score))
    end
    patience=5
    for epoch in epoch0+1:epochs
        stale>=patience && break
        recovery_budget_guard(log)
        Random.seed!(seed+epoch);CUDA.seed!(seed+epoch)
        inertia=0.9+0.09*(epoch-1)/max(1,epochs-1)
        seconds=@elapsed mini_batch_em_with_reg(bpc,train_gpu,1;
            batch_size=min(256,size(trn,1)),pseudocount=0.1,
            param_inertia=inertia,param_inertia_end=inertia,
            soft_reg=0.0,soft_reg_width=1,ent_reg=0.0,verbose=false)
        update_parameters(bpc)
        @assert stats(root)==before "Topology changed during fixed-structure EM"
        score=summarize(native_ll(bpc,val_gpu),val,pad,v)
        if score["bpt"]<best-1e-4
            best=score["bpt"];stale=0
            atomic_pc(joinpath(outdir,"best.jpc.gz"),[root])
        else
            stale+=1
        end
        atomic_pc(joinpath(outdir,"last.jpc.gz"),[root])
        state=Dict("epoch"=>epoch,"best_bpt"=>best,"stale"=>stale,"seed"=>seed)
        tmp=statefile*".tmp";write(tmp,String(JSON.dumps(state)));mv(tmp,statefile;force=true)
        emit(log,Dict("kind"=>"epoch","epoch"=>epoch,"seconds"=>seconds,"inertia"=>inertia,"validation"=>score,"best_bpt"=>best))
    end
    bpc=train_gpu=val_gpu=root=nothing;GC.gc();CUDA.reclaim()
    bestroot=read_mhpc(checkpoint_path(outdir,"best"))[1]
    validate(bestroot,trn,pad,v,log)
    write(joinpath(outdir,"TRAIN_DONE"),"complete\n")
    bestroot
end

function sample_ids(ntrain,nval)
    rng=MersenneTwister(0)
    tr=randperm(rng,ntrain)[1:min(20000,ntrain)]
    va=randperm(rng,nval)[1:min(5000,nval)]
    tr,va
end
