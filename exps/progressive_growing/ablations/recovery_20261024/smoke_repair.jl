include(joinpath(ENV["TOKEN_REF_EXP"], "common.jl"))
const ARM = ARGS[1]
const POS = parse(Int, ARGS[2])
const CID = parse(Int, ARGS[3])
const WORK = joinpath(EXP, "recovery_20261024", "smoke", ARM)
mkpath(WORK)
ENV["TOKEN_PG_WORK"] = WORK
include(joinpath(EXP, "engine/pg.jl"))
token_py, feature_py = RI.position_inputs(ARM, POS, CID-1)
tokens = Int32.(Array(token_py))
features = Float32.(Array(feature_py))
rows = min(64, size(tokens,1))
tokens = tokens[1:rows,:]
features = features[1:rows,:]
Random.seed!(123); CUDA.seed!(123)
ENV["LOW_SEED"] = "123"
ENV["LOW_EPOCHS"] = "1"
progressive_growing("wikitext", tokens, features, zeros(Int32,0,1),
    zeros(Float32,0,size(features,2)), CID, "ref";
    num_init_clusters=Int(CFG["initial_heads"]),
    num_final_clusters=Int(CFG["final_heads"]),
    num_latents=Int(CFG["low_latents"]), max_grow_frac=0.4,
    batch_size=min(Int(CFG["low_batch"]),rows),
    prune_threshold=Float64(CFG["prune_threshold"]), wikitext_num_cats=VOCAB)
checkpoint = joinpath(WORK,"temp/temp_wikitext/final_pcs/ref",string(CID),"final_pc_4.jpc")
pcs = read_mhpc(checkpoint)
@assert length(pcs) == 4
checks = validate_heads(pcs,tokens)
atomic_dump(joinpath(WORK,"PASS.json"),Dict("arm"=>ARM,"position"=>POS,"cid"=>CID,"checks"=>checks))
println("PASS: repaired engine trains, saves, reloads and validates native-token likelihoods")
