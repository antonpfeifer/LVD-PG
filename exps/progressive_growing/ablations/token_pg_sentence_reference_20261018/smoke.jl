include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
include(joinpath(EXP,"top_core.jl"))
include(joinpath(EXP,"compile_model.jl"))
ENV["TOKEN_PG_WORK"]=joinpath(EXP,"smoke/pg");mkpath(ENV["TOKEN_PG_WORK"])
ENV["LOW_SEED"]=string(CFG["seed"]);ENV["LOW_EPOCHS"]="1"
include(joinpath(EXP,"engine/pg.jl"))
function main()
    Random.seed!(Int(CFG["seed"]));CUDA.seed!(Int(CFG["seed"]))
    out=joinpath(EXP,"smoke/checks.jsonl")
    pyimport("faiss")
    # Real historical PG path, original token IDs above the byte range, empty
    # validation subsets as used in the full token-level training jobs.
    ids=reshape(Int32.(repeat([256,512,10000,50282,50367,1,23,2500],8)),:,1)
    feat=Float32.(Array(NPY.load(joinpath(EXP,"smoke/features/pos01.npy"))))
    progressive_growing("wikitext",ids,feat,zeros(Int32,0,1),zeros(Float32,0,size(feat,2)),
        1,"smoke";num_init_clusters=2,num_final_clusters=4,num_latents=2,
        batch_size=16,prune_threshold=1e-4,wikitext_num_cats=VOCAB)
    path=joinpath(ENV["TOKEN_PG_WORK"],"temp/temp_wikitext/final_pcs/smoke/1/final_pc_4.jpc")
    pcs=read_mhpc(path);@assert length(pcs)==4
    emit(out,Dict("kind"=>"actual_pg_passed","checks"=>validate_heads(pcs,ids),"stats"=>model_stats(pcs)))
    # Variable head alphabets are important because all arms share the same
    # total component budget rather than the same per-position K.
    hp=[3,5];h=2
    initial=[fill(1f0/k,h,k) for k in hp]
    root=build_top(hp,initial,h)
    ev=rand(Float32,8,2,5).*(-2f0)
    emit(out,Dict("kind"=>"ragged_top_before_em","checks"=>validate_top(root,ev)))
    bpc=CuBitsProbCircuit(root)
    for _ in 1:3
        mini_batch_em_with_reg(bpc,cu(ev),1;batch_size=8,param_inertia=0.99,param_inertia_end=0.99,
            pseudocount=0.1,soft_reg=0.0,soft_reg_width=1,ent_reg=0.0,verbose=false)
    end
    update_parameters(bpc)
    emit(out,Dict("kind"=>"ragged_top_after_streamed_em","checks"=>validate_top(root,ev)))
    # Independent hierarchical -> ordinary token-ID composition, including
    # missing positions (no padding ID substitution and no mod 256).
    obs=observed_tokens(Int32[256 512;10000 -1;50367 50282;23 2500])
    low1=pcs[1:3];low2=vcat(pcs,[read_mhpc(path)[1]])
    soft=zeros(Float32,4,2,5)
    for (pos,low) in enumerate([low1,low2])
        valid=findall(i->!ismissing(obs[i,pos]),1:size(obs,1))
        vals=reshape(Int32.(obs[valid,pos]),:,1)
        soft[valid,pos,1:length(low)].=Array(loglikelihoods(CuMultiHeadBitsProbCircuit(low),cu(vals),nothing;batch_size=4))
    end
    root0=build_top(hp,initial,h)
    saved=joinpath(EXP,"smoke/top.jpc");save_model(saved,root0)
    expected=Float64.(vec(Array(loglikelihoods_probcat(CuBitsProbCircuit(root0),cu(soft);batch_size=4))))
    compiled=read_mhpc(saved)[1]
    collapse_position!(compiled,1,low1);collapse_position!(compiled,2,low2)
    actual=Float64.(vec(Array(loglikelihoods(CuMultiHeadBitsProbCircuit([compiled]),cu(obs),nothing;batch_size=4))))
    err=maximum(abs.(expected-actual));@assert err<0.03
    checks=validate_heads([compiled],obs)
    atomic_dump(joinpath(EXP,"smoke/result.json"),Dict("all_checks_passed"=>true,"pycall_python"=>PyCall.pyprogramname,
        "vocabulary"=>VOCAB,"pg_trains_actual_token_ids"=>true,"compiled_composition_error"=>err,"compiled_checks"=>checks))
    write(joinpath(EXP,"READY_SMOKE"),"verified\n")
    println("All reference GPU smoke checks passed");flush(stdout)
end
main()
