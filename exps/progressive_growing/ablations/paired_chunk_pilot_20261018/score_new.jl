include(joinpath(ENV["PAIR_EXP"],"common.jl"))
arm=ARGS[1];@assert arm in ("cluster","direct")
mkpath(joinpath(EXP,"scores"))
for split in ["train","dev","test"]
    data=loadarr(split*"_tokens")
    chunks=Matrix{Float64}[]
    for cid in 1:4
        pcs=read_mhpc(joinpath(EXP,"work",arm,"token_models","$(cid).jpc"))
        if split=="train" && cid==1
            validate_heads(pcs,data,joinpath(EXP,arm*"_progress.jsonl"))
        end
        push!(chunks,score_heads(pcs,data))
        pcs=nothing;GC.gc();CUDA.reclaim()
    end
    NP.save(joinpath(EXP,"scores",arm*"_"*split*"_heads.npy"),hcat(chunks...))
end
