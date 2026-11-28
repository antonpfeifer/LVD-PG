using PyCall, NPZ, Random, Statistics, Printf, SHA
using CUDA, ProbabilisticCircuits, VariationalJuice
const EXP = ENV["PAIR_EXP"]
const SEED = 20261018
const JSON = pyimport("json")
const NP = pyimport("numpy")
loadarr(name, T=Int32) = T.(Array(NP.load(joinpath(EXP,"data",name*".npy"))))
function emit(path, row)
    text = String(JSON.dumps(row; default=py"lambda x: x.tolist()"))
    open(path,"a") do io; println(io,text); end
    println(text); flush(stdout)
end
function logsum(x)
    m = maximum(x)
    isfinite(m) ? m + log(sum(exp.(x .- m))) : m
end
function cpu_tokens(root, data; missing=false)
    n = size(data,1)
    memo = IdDict{ProbCircuit,Vector{Float64}}()
    function rec(node)
        get!(memo,node) do
            if isinput(node)
                lp = Float64.(dist(node).logps)
                @assert length(lp) == 50368 "wrong token vocabulary"
                @assert abs(sum(exp.(lp))-1.0) < 2e-4 "unnormalized token leaf"
                missing ? fill(log(sum(exp.(lp))),n) : lp[Int.(data[:,randvar(node)]) .+ 1]
            elseif ismul(node)
                reduce(+,map(rec,inputs(node)))
            else
                t = hcat(map(rec,inputs(node))...) .+ reshape(Float64.(node.params),1,:)
                [logsum(t[i,:]) for i in 1:n]
            end
        end
    end
    rec(root)
end
function cpu_soft(root, ev)
    n = size(ev,1)
    memo = IdDict{ProbCircuit,Vector{Float64}}()
    function rec(node)
        get!(memo,node) do
            if isinput(node)
                log.(exp.(Float64.(ev[:,randvar(node),:])) * exp.(Float64.(dist(node).logps)))
            elseif ismul(node)
                reduce(+,map(rec,inputs(node)))
            else
                t = hcat(map(rec,inputs(node))...) .+ reshape(Float64.(node.params),1,:)
                [logsum(t[i,:]) for i in 1:n]
            end
        end
    end
    rec(root)
end
function validate_heads(pcs, data, output)
    rows = collect(1:min(8,size(data,1)))
    small = data[rows,:]
    gpu = Float64.(Array(loglikelihoods(CuMultiHeadBitsProbCircuit(pcs),cu(small),nothing;batch_size=8)))
    ref = hcat([cpu_tokens(pc,small) for pc in pcs]...)
    err = maximum(abs.(gpu-ref))
    @assert err < 0.01 "GPU token likelihood differs from independent CPU evaluation"
    missingerr = maximum(abs.(vcat([cpu_tokens(pc,small;missing=true) for pc in pcs]...)))
    @assert missingerr < 0.01 "Full-vocabulary marginal probability is not one"
    emit(output,Dict("kind"=>"likelihood_check","cpu_gpu_max_error"=>err,
        "normalization_max_log_error"=>missingerr,"data_max_token_id"=>maximum(small),
        "vocabulary"=>50368,"head_count"=>length(pcs)))
end
function score_heads(pcs, data; batch=256)
    m=CuMultiHeadBitsProbCircuit(pcs); x=cu(data)
    ll=Float64.(Array(loglikelihoods(m,x,nothing;batch_size=min(batch,size(data,1)))))
    @assert all(isfinite,ll)
    CUDA.unsafe_free!(x)
    ll
end
function summary(ll, npos)
    total=sum(Float64.(ll)); nt=length(ll)*npos
    Dict("n_chunks"=>length(ll),"n_tokens"=>nt,"sum_loglikelihood"=>total,
        "bpt"=>-total/log(2.0)/nt,"ppl"=>exp(-total/nt))
end

function model_stats(pcs)
    seen=IdDict{ProbCircuit,Bool}()
    for pc in pcs
        foreach(pc) do node; seen[node]=true; end
    end
    leaves=[n for n in keys(seen) if isinput(n)]
    sums=[n for n in keys(seen) if issum(n)]
    Dict("unique_nodes"=>length(seen),"categorical_leaves"=>length(leaves),
        "categorical_parameters"=>sum(length(dist(n).logps) for n in leaves),
        "sum_parameters"=>sum(length(n.params) for n in sums;init=0))
end
