# Fixed-structure token-objective ablation. Existing checkpoints are read only.
using PyCall, NPZ, Printf, Random, Statistics, SHA
using CUDA, ProbabilisticCircuits, VariationalJuice

const REPO = "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg"
const TASK = "pos50_token800_indep200_init2_final4_abl_sent200_tok800"
const SEED = 20261018
pushfirst!(PyVector(pyimport("sys")["path"]), @__DIR__)
evmod = pyimport("evidence")
json = pyimport("json")

function emit(path, row)
    encoded = String(json.dumps(row; default=py"lambda value: value.tolist()"))
    open(path, "a") do io
        println(io, encoded)
    end
    println(encoded); flush(stdout)
end

function cpu_ll(root, evidence)
    # Independent, ordinary DAG evaluation in Float64 for a few examples.
    n = size(evidence, 1)
    memo = IdDict{ProbCircuit,Vector{Float64}}()
    function rec(node)
        get!(memo, node) do
            if isinput(node)
                p = randvar(node)
                probs = exp.(Float64.(evidence[:, p, :])) * exp.(Float64.(dist(node).logps))
                log.(probs)
            elseif ismul(node)
                reduce(+, map(rec, inputs(node)))
            else
                terms = hcat(map(rec, inputs(node))...) .+ reshape(Float64.(node.params), 1, :)
                m = maximum(terms; dims=2)
                vec(m .+ log.(sum(exp.(terms .- m); dims=2)))
            end
        end
    end
    rec(root)
end

function summarize(lls, lengths, ids)
    nt = sum(Int64.(lengths[ids]))
    Dict("n_sentences"=>length(ids), "n_tokens"=>nt,
         "sum_loglikelihood"=>sum(Float64.(lls[ids])),
         "bpt"=>-sum(Float64.(lls[ids])) / log(2.0) / nt)
end

function fit_priors(lls)
    n,h = size(lls)
    pi = fill(1.0/h, h)
    for _ in 1:200
        z = Float64.(lls) .+ reshape(log.(pi), 1, :)
        z .-= maximum(z; dims=2)
        z = exp.(z); z ./= sum(z; dims=2)
        new = vec(sum(z; dims=1)) ./ n
        new = max.(new, 1e-8); new ./= sum(new)
        delta = maximum(abs.(new .- pi)); pi = new
        delta < 1e-9 && break
    end
    pi
end

function run(cid, outdir; epochs=10, patience=2, inertia=0.99, objective="token")
    @assert objective in ("token", "cluster")
    Random.seed!(SEED + cid)
    mkpath(outdir)
    output = joinpath(outdir, "cid$(cid).jsonl")
    isfile(output) && error("Refusing to overwrite existing result $(output)")
    source = joinpath(REPO, "exps/progressive_growing/temp/temp_wikitext/final_pcs", TASK, string(cid), "final_pc_4.jpc")
    pcs = read_mhpc(source)
    trn_py,val_py,tl_py,vl_py,tc_py = evmod.prepare(REPO, cid)
    trn = Float32.(Array(trn_py)); val = Float32.(Array(val_py))
    trn_lens = Int32.(Array(tl_py)); val_lens = Int32.(Array(vl_py))
    trn_clusters = Int32.(Array(tc_py))
    trn_py=val_py=tl_py=vl_py=tc_py=nothing; GC.gc()
    pyimport("gc").collect()
    npos,k = size(trn,2),size(trn,3)
    # Keep the validation split separate from the retrospective prior audit.
    # Use half for checkpoint selection, half only for the paired final score.
    order = randperm(MersenneTwister(SEED + cid), size(val,1))
    monitor = order[1:2:end]; test = order[2:2:end]
    gpu_trn = cu(trn); gpu_val = cu(val)
    training_input = objective == "token" ? gpu_trn : cu(trn_clusters)
    trn_head_lls = Array(loglikelihoods(CuMultiHeadBitsProbCircuit(pcs), gpu_trn, nothing; batch_size=256))
    priors = fit_priors(trn_head_lls)
    assigned = [q.I[2] for q in findmax(trn_head_lls; dims=2)[2][:]]
    train_diag = summarize([trn_head_lls[i,assigned[i]] for i in axes(trn_head_lls,1)],trn_lens,collect(eachindex(trn_lens)))
    trn_head_lls=nothing; GC.gc()
    root = summate(pcs); root.params .= Float32.(log.(priors))
    bpc = CuBitsProbCircuit(root)
    check_rows = 1:min(8,size(trn,1))
    ref = cpu_ll(root, trn[check_rows,:,:])
    observed = Float64.(Array(loglikelihoods_probcat(bpc, cu(trn[check_rows,:,:]); batch_size=8)))
    check_error = maximum(abs.(ref-observed))
    @assert check_error < 0.005 "CPU and GPU soft-evidence likelihoods disagree"
    missing_ll = Array(loglikelihoods_probcat(bpc, CUDA.zeros(Float32,2,npos,k);batch_size=2))
    @assert maximum(abs.(missing_ll)) < 0.005 "Marginalizing all token positions must give probability 1"
    nodes_before=length(bpc.nodes); edges_before=length(bpc.edge_layers_up.vectors)
    baseline_trn = Array(loglikelihoods_probcat(bpc,gpu_trn;batch_size=256))
    baseline_val = Array(loglikelihoods_probcat(bpc,gpu_val;batch_size=256))
    baseline_test = summarize(baseline_val,val_lens,test)
    monitor_score = summarize(baseline_val,val_lens,monitor)["bpt"]
    best_score=monitor_score; best_epoch=0; stale=0
    bestfile=joinpath(outdir,"cid$(cid)_best.jpc")
    write_mhpc(bestfile,[root])
    emit(output,Dict("kind"=>"baseline","cid"=>cid,"task"=>TASK,"seed"=>SEED+cid,
        "source_sha256"=>bytes2hex(sha256(read(source))),"heads"=>length(pcs),"token_clusters"=>k,
        "nodes"=>nodes_before,"edges"=>edges_before,"cpu_gpu_max_error"=>check_error,
        "fixed_shared_emissions"=>true,"inertia"=>inertia,"pseudocount"=>0.1,"objective"=>objective,
        "train"=>summarize(baseline_trn,trn_lens,collect(eachindex(trn_lens))),
        "monitor"=>summarize(baseline_val,val_lens,monitor),"test"=>baseline_test,
        "oracle_best_head_train_diagnostic"=>train_diag,"initial_head_priors"=>priors))
    baseline_trn=baseline_val=nothing; GC.gc()
    for epoch in 1:epochs
        t=@elapsed mini_batch_em_with_reg(bpc,training_input,1;
            batch_size=min(256,size(trn,1)), pseudocount=0.1,
            param_inertia=inertia,param_inertia_end=inertia,
            soft_reg=0.0,soft_reg_width=1,ent_reg=0.0)
        update_parameters(bpc)
        # No held-out test scoring here: checkpoint selection uses monitor only.
        all_val = Array(loglikelihoods_probcat(bpc,gpu_val;batch_size=256))
        score=summarize(all_val,val_lens,monitor)
        @assert length(bpc.nodes)==nodes_before && length(bpc.edge_layers_up.vectors)==edges_before
        if score["bpt"] < best_score - 1e-4
            best_score=score["bpt"];best_epoch=epoch;stale=0
            write_mhpc(bestfile,[root])
        else
            stale+=1
        end
        emit(output,Dict("kind"=>"epoch","cid"=>cid,"epoch"=>epoch,"seconds"=>t,
            "monitor"=>score,"best_epoch"=>best_epoch))
        stale>=patience && break
    end
    bestroot=read_mhpc(bestfile)[1]
    bestbpc=CuBitsProbCircuit(bestroot)
    final_train=Array(loglikelihoods_probcat(bestbpc,gpu_trn;batch_size=256))
    final_val=Array(loglikelihoods_probcat(bestbpc,gpu_val;batch_size=256))
    emit(output,Dict("kind"=>"final","cid"=>cid,"best_epoch"=>best_epoch,
        "train"=>summarize(final_train,trn_lens,collect(eachindex(trn_lens))),
        "monitor"=>summarize(final_val,val_lens,monitor),
        "test"=>summarize(final_val,val_lens,test),"structure_unchanged"=>true,
        "fixed_shared_emissions"=>true))
end

cid=parse(Int,ARGS[1]); outdir=ARGS[2]
run(cid,outdir;epochs=parse(Int,get(ENV,"TOKEN_EM_EPOCHS","10")),
    objective=get(ENV,"TOKEN_EM_OBJECTIVE","token"))
