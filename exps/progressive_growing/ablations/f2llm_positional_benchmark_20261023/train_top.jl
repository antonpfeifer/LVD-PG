include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
include(joinpath(EXP,"top_core.jl"))
function main()
    isfile(joinpath(EXP,"tops/DONE")) && return
    Random.seed!(0);CUDA.seed!(0)
    data=pycall(RI.Evidence,PyObject,"sentence")
    hp=Int.(Array(data.hp));initial,_=data.initial_probabilities(0,64)
    root=build_top(hp,[Float32.(Array(a)) for a in initial],64)
    check=validate_top(root,block_evidence(data,"dev",0,8))
    tr=cu(block_evidence(data,"train",0,Int(data.n("train"))))
    dv=cu(block_evidence(data,"dev",0,Int(data.n("dev"))))
    bpc=CuBitsProbCircuit(root)
    for (inertia1,inertia2,width) in [(0.9,0.99,3),(0.99,0.999,5)]
        mini_batch_em_with_reg(bpc,tr,10;batch_size=256,param_inertia=inertia1,param_inertia_end=inertia2,
            pseudocount=0.1,soft_reg=0.0,soft_reg_width=width,ent_reg=0.0,
            log_mode="plain",verbose=true,eval_dataset=dv,eval_interval=3)
        update_parameters(bpc)
    end
    CUDA.unsafe_free!(tr);CUDA.unsafe_free!(dv);GC.gc();CUDA.reclaim()
    check2=validate_top(root,block_evidence(data,"dev",0,8))
    mkpath(joinpath(EXP,"tops"));save_model(joinpath(EXP,"tops/final.jpc"),root)
    bpc=CuBitsProbCircuit(root)
    mkpath(joinpath(EXP,"scores"))
    for split in ["train","dev","test"]
        full_score(bpc,data,split;save_path=joinpath(EXP,"scores","original_$(split)_ll.npy"))
    end
    atomic_dump(joinpath(EXP,"tops/manifest.json"),Dict("primary_protocol"=>"final fixed 10+10 epochs; matches production sample rows and optimizer schedule",
        "seed"=>0,"heads_per_position"=>hp,"top_stats"=>model_stats([root]),"checks_initial"=>check,"checks_final"=>check2,
        "data_manifest_sha256"=>bytes2hex(sha256(read(joinpath(EXP,"data_manifest.json"))))))
    write(joinpath(EXP,"tops/DONE"),"verified\n")
end
main()
