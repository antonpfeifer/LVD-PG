include(joinpath(ENV["PAIR_EXP"],"common.jl"))
Random.seed!(SEED);CUDA.seed!(SEED)
const NSTATES=32
mkpath(joinpath(EXP,"scores"));mkpath(joinpath(EXP,"models"))
out=joinpath(EXP,"old_top_progress.jsonl")
function pseudo(split)
    data=loadarr(split*"_tokens")
    ev=Array{Float32}(undef,size(data,1),32,NSTATES)
    for pos in 1:32
        pcs=ProbCircuit[]
        for cid in 1:8
            id=(pos-1)*8+cid
            folder=joinpath(EXP,"work/old/temp/temp_wikitext/final_pcs/old",string(id))
            candidates=filter(f->startswith(f,"final_pc_") && endswith(f,".jpc"),readdir(folder))
            @assert length(candidates)==1
            append!(pcs,read_mhpc(joinpath(folder,only(candidates))))
        end
        @assert 1<=length(pcs)<=NSTATES
        actual=score_heads(pcs,data[:,pos:pos])
        # Rare clusters use the native head cap. Duplicate likelihood columns
        # to keep a rectangular categorical alphabet; no model is retrained.
        ev[:,pos,:] .= hcat(actual,repeat(actual[:,1:1],1,NSTATES-size(actual,2)))
        pcs=nothing;GC.gc();CUDA.reclaim()
    end
    ev
end
function pilot_leaf_pcs(pos;num_hidden_cats)
    [begin
        ps=rand(Float32,NSTATES).*0.01f0
        ps[idx]+=1f0;ps./=sum(ps)
        PlainInputNode(pos,Categorical(log.(ps)))
    end for idx in 1:8]
end
pilot_edge_params(a,b;num_hidden_cats)=fill(0.2f0,8,8)
function main()
tr=pseudo("train");dv=pseudo("dev")
root=customized_hclt_p2([(i,i+1) for i in 1:31],NSTATES,8;
    get_leaf_pcs=pilot_leaf_pcs,get_edge_params=pilot_edge_params,parameterize_leaf_edge=true)
init_parameters(root;perturbation=0.4)
bpc=CuBitsProbCircuit(root);tg=cu(tr);dg=cu(dv)
ref=cpu_soft(root,tr[1:8,:,:])
actual=Float64.(Array(loglikelihoods_probcat(bpc,cu(tr[1:8,:,:]);batch_size=8)))
err=maximum(abs.(ref-actual));@assert err<0.01
norm=Float64.(Array(loglikelihoods_probcat(bpc,CUDA.zeros(Float32,2,32,NSTATES);batch_size=2)))
@assert maximum(abs.(norm))<0.01
emit(out,Dict("kind"=>"top_likelihood_check","cpu_gpu_max_error"=>err,"normalization_max_log_error"=>maximum(abs.(norm))))
best=Inf;bestep=0;path=joinpath(EXP,"models/old_top_best.jpc")
for epoch in 0:20
    if epoch>0
        mini_batch_em_with_reg(bpc,tg,1;batch_size=256,param_inertia=0.9,param_inertia_end=0.9,
            pseudocount=0.1,soft_reg=0.0,soft_reg_width=3,ent_reg=0.0)
        update_parameters(bpc)
    end
    ll=Float64.(Array(loglikelihoods_probcat(bpc,dg;batch_size=256)))
    score=summary(ll,32)
    if score["bpt"]<best-1e-5
        best=score["bpt"];bestep=epoch;write_mhpc(path,[root])
    end
    emit(out,Dict("kind"=>"epoch","epoch"=>epoch,"dev"=>score,"best_epoch"=>bestep))
end
bestroot=read_mhpc(path)[1];bestbpc=CuBitsProbCircuit(bestroot)
ref=cpu_soft(bestroot,dv[1:8,:,:]);actual=Float64.(Array(loglikelihoods_probcat(bestbpc,cu(dv[1:8,:,:]);batch_size=8)))
@assert maximum(abs.(ref-actual))<0.01
scores=Dict{String,Any}()
for (split,ev) in [("train",tr),("dev",dv)]
    ll=Float64.(Array(loglikelihoods_probcat(bestbpc,cu(ev);batch_size=256)))
    @assert all(isfinite,ll)
    NP.save(joinpath(EXP,"scores","old_"*split*"_ll.npy"),ll)
    scores[split]=summary(ll,32)
end
tr=dv=tg=dg=nothing;GC.gc();CUDA.reclaim()
te=pseudo("test")
ll=Float64.(Array(loglikelihoods_probcat(bestbpc,cu(te);batch_size=256)))
@assert all(isfinite,ll)
NP.save(joinpath(EXP,"scores/old_test_ll.npy"),ll);scores["test"]=summary(ll,32)
row=Dict("arm"=>"old","kind"=>"final","seed"=>SEED,"best_epoch"=>bestep,
    "evaluation"=>"full normalized HCLT marginal over every positional head; Int32 token IDs", "splits"=>scores,
    "top_stats"=>model_stats([bestroot]),"top_nodes"=>length(bestbpc.nodes),"top_edges"=>length(bestbpc.edge_layers_up.vectors))
target=joinpath(EXP,"scores/old_final.json")
open(target*".tmp","w") do io;print(io,String(JSON.dumps(row)));end
mv(target*".tmp",target;force=true)
emit(out,row)

end
main()
