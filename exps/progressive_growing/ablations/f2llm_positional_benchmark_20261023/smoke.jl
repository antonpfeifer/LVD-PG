include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
include(joinpath(EXP,"top_core.jl"))
ENV["TOKEN_PG_WORK"]=joinpath(EXP,"smoke/pg");mkpath(ENV["TOKEN_PG_WORK"])
ENV["LOW_SEED"]="0";ENV["LOW_EPOCHS"]="1"
include(joinpath(EXP,"engine/pg.jl"))
function main()
    Random.seed!(0);CUDA.seed!(0)
    ids=reshape(Int32.(repeat([256,512,10000,65536,151642,1,23,2500],8)),:,1)
    feat=Float32.(Array(RI.smoke_features()))
    # Python slicing through PyCall can differ from Julia indexing; assert exact fixture dimensions.
    @assert size(feat)==(64,2560)
    progressive_growing("wikitext",ids,feat,zeros(Int32,0,1),zeros(Float32,0,2560),1,"smoke";
        num_init_clusters=2,num_final_clusters=4,num_latents=2,batch_size=16,prune_threshold=1e-4,wikitext_num_cats=VOCAB)
    path=joinpath(ENV["TOKEN_PG_WORK"],"temp/temp_wikitext/final_pcs/smoke/1/final_pc_4.jpc")
    pcs=read_mhpc(path);@assert length(pcs)==4
    check=validate_heads(pcs,ids)
    hp=[3,5];initial=[fill(1f0/k,2,k) for k in hp];root=build_top(hp,initial,2)
    ev=rand(Float32,8,2,5).*(-2f0);before=validate_top(root,ev)
    bpc=CuBitsProbCircuit(root);mini_batch_em_with_reg(bpc,cu(ev),1;batch_size=8,param_inertia=0.9,param_inertia_end=0.99,
        pseudocount=0.1,soft_reg=0.0,soft_reg_width=3,ent_reg=0.0,verbose=false)
    update_parameters(bpc);after=validate_top(root,ev)
    atomic_dump(joinpath(EXP,"smoke/checks.json"),Dict("token_checks"=>check,"top_before"=>before,"top_after"=>after,"full_vocab"=>VOCAB))
    write(joinpath(EXP,"READY_SMOKE"),"verified\n")
    println("F2LLM full-token original-PG and chain smoke PASS");flush(stdout)
end
main()
