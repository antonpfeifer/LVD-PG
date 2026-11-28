using PyCall, NPZ, Random, Statistics, Printf, SHA
using CUDA, ProbabilisticCircuits, VariationalJuice
const EXP=ENV["TOKEN_REF_EXP"]
pushfirst!(PyVector(pyimport("sys")["path"]),EXP)
const RI=pyimport("refio")
const JSONMOD=pyimport("json")
const NPY=pyimport("numpy")
const CFG=pycall(JSONMOD.loads,PyAny,read(joinpath(EXP,"config.json"),String))
const VOCAB=Int(CFG["vocabulary"])
function emit(path,row)
    text=String(JSONMOD.dumps(row;default=py"lambda x: x.tolist()"))
    mkpath(dirname(path));open(path,"a") do io;println(io,text);end
    println(text);flush(stdout)
end
atomic_dump(path,row)=RI.atomic_dump(path,row)
function logsum(x)
    m=maximum(x);isfinite(m) ? m+log(sum(exp.(x.-m))) : m
end
function cpu_tokens(root,data;missing=false)
    memo=IdDict{ProbCircuit,Vector{Float64}}();n=size(data,1)
    function rec(node)
        get!(memo,node) do
            if isinput(node)
                lp=Float64.(dist(node).logps)
                @assert length(lp)==VOCAB
                @assert abs(sum(exp.(lp))-1)<1e-3
                missing ? fill(log(sum(exp.(lp))),n) : [ismissing(v) ? 0.0 : lp[Int(v)+1] for v in data[:,randvar(node)]]
            elseif ismul(node)
                reduce(+,map(rec,inputs(node)))
            else
                t=hcat(map(rec,inputs(node))...).+reshape(Float64.(node.params),1,:)
                [logsum(t[i,:]) for i in 1:n]
            end
        end
    end
    rec(root)
end
function cpu_soft(root,ev)
    memo=IdDict{ProbCircuit,Vector{Float64}}();n=size(ev,1)
    function rec(node)
        get!(memo,node) do
            if isinput(node)
                lp=Float64.(dist(node).logps);p=randvar(node)
                log.(exp.(Float64.(ev[:,p,1:length(lp)]))*exp.(lp))
            elseif ismul(node)
                reduce(+,map(rec,inputs(node)))
            else
                t=hcat(map(rec,inputs(node))...).+reshape(Float64.(node.params),1,:)
                [logsum(t[i,:]) for i in 1:n]
            end
        end
    end
    rec(root)
end
function validate_heads(pcs,data)
    small=data[1:min(8,size(data,1)),:]
    obs=Float64.(Array(loglikelihoods(CuMultiHeadBitsProbCircuit(pcs),cu(small),nothing;batch_size=size(small,1))))
    ref=hcat([cpu_tokens(pc,small) for pc in pcs]...)
    err=maximum(abs.(obs-ref));@assert err<0.005 "Token IDs or likelihoods disagree with independent CPU evaluation"
    norm=maximum(abs.(vcat([cpu_tokens(pc,small;missing=true) for pc in pcs]...)))
    @assert norm<0.001 "Token PC is not normalized"
    Dict("cpu_gpu_max_error"=>err,"normalization_max_log_error"=>norm,"max_observed_token_id"=>maximum(skipmissing(small)))
end
function validate_top(root,ev)
    n=min(8,size(ev,1));small=ev[1:n,:,:]
    m=CuBitsProbCircuit(root)
    obs=Float64.(Array(loglikelihoods_probcat(m,cu(small);batch_size=n)))
    err=maximum(abs.(obs-cpu_soft(root,small)));@assert err<0.01
    missing=Array(loglikelihoods_probcat(m,CUDA.zeros(Float32,2,size(ev,2),size(ev,3));batch_size=2))
    norm=maximum(abs.(missing));@assert norm<0.01
    Dict("cpu_gpu_max_error"=>err,"normalization_max_log_error"=>norm)
end
function model_stats(pcs)
    seen=IdDict{ProbCircuit,Bool}()
    for pc in pcs;foreach(pc) do node;seen[node]=true;end;end
    ls=[n for n in keys(seen) if isinput(n)];ss=[n for n in keys(seen) if issum(n)]
    Dict("unique_nodes"=>length(seen),"categorical_leaves"=>length(ls),
        "categorical_slots"=>sum(length(dist(n).logps) for n in ls),
        "sum_parameters"=>sum((length(n.params) for n in ss);init=0))
end
function save_model(path,root)
    mkpath(dirname(path));tmp=path*".tmp.jpc";write_mhpc(tmp,[root]);mv(tmp,path;force=true)
end
