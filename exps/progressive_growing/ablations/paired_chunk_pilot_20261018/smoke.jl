include(joinpath(ENV["PAIR_EXP"],"common.jl"))
pyimport("faiss")
emit(joinpath(EXP,"smoke.jsonl"),Dict("kind"=>"runtime","pycall_python"=>PyCall.pyprogramname,"julia"=>string(VERSION)))
Random.seed!(SEED);CUDA.seed!(SEED)
v=50368
p=collect(1.0:v);p./=sum(p)
root=PlainInputNode(1,Categorical(Float32.(log.(p))))
data=reshape(Int32[1,256,512,10000,50282,50367],:,1)
validate_heads([root],data,joinpath(EXP,"smoke.jsonl"))
wrong=cpu_tokens(root,Int32.(mod.(data,256)))
right=cpu_tokens(root,data)
@assert maximum(abs.(right-wrong))>1.0 "smoke check cannot detect byte truncation"
soft=reshape(Float32.(log.(p[Int.(data[:,1]).+1])),:,1,1)
softroot=summate([PlainInputNode(1,Categorical(Float32[0])),PlainInputNode(1,Categorical(Float32[0]))])
softroot.params .= Float32(-log(2.0))
gpu=Float64.(Array(loglikelihoods_probcat(CuBitsProbCircuit(softroot),cu(soft);batch_size=6)))
@assert maximum(abs.(gpu-right))<0.001
emit(joinpath(EXP,"smoke.jsonl"),Dict("kind"=>"passed","actual_vocab"=>v,"detects_mod256"=>true,"soft_evidence_checked"=>true))
# Exercise the actual soft-evidence top-HCLT EM route before expensive jobs.
function toy_leaf(pos;num_hidden_cats)
    [PlainInputNode(pos,Categorical(fill(Float32(-log(4.0)),4))) for _ in 1:2]
end
toy_edges(a,b;num_hidden_cats)=fill(0.2f0,2,2)
top=customized_hclt_p2([(1,2)],4,2;get_leaf_pcs=toy_leaf,get_edge_params=toy_edges,parameterize_leaf_edge=true)
init_parameters(top;perturbation=0.4)
bpc=CuBitsProbCircuit(top)
ev=Float32.(reshape(collect(range(-0.9,-0.1;length=48)),6,2,4))
ref=cpu_soft(top,ev)
observed=Float64.(Array(loglikelihoods_probcat(bpc,cu(ev);batch_size=6)))
@assert maximum(abs.(ref-observed))<0.001
mini_batch_em_with_reg(bpc,cu(ev),1;batch_size=6,pseudocount=0.1,
    param_inertia=0.9,param_inertia_end=0.9,soft_reg=0.0,soft_reg_width=3,ent_reg=0.0)
update_parameters(bpc)
ref=cpu_soft(top,ev)
observed=Float64.(Array(loglikelihoods_probcat(bpc,cu(ev);batch_size=6)))
@assert maximum(abs.(ref-observed))<0.001
missing=Float64.(Array(loglikelihoods_probcat(bpc,CUDA.zeros(Float32,2,2,4);batch_size=2)))
@assert maximum(abs.(missing))<0.001
emit(joinpath(EXP,"smoke.jsonl"),Dict("kind"=>"top_hclt_em_passed","cpu_gpu_max_error"=>maximum(abs.(ref-observed))))
