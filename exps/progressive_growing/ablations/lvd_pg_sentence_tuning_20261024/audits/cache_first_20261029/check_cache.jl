using NPZ
using PyCall
include(joinpath(@__DIR__, "cache_ids.jl"))

parent = ENV["PARENT_TUNE_ROOT"]
inventory = pyimport("json").loads(read(joinpath(parent, "data_inventory.json"), String))
checked = 0
for cid in Int.(inventory["screen_cids"]), pos in 1:50
    path = joinpath(parent, "caches/25_1_1234", "clusters_800_token_pos$(pos)_cid$(cid)_s200.npz")
    sizes = inventory["screen_counts"][string(cid)]
    cached = tuning_cached_token_ids(path, Int(sizes["train"]), Int(sizes["validation"]), 800)
    @assert cached !== nothing
    direct = NPZ.npzread(path)
    @assert isequal(cached[1], direct["sentence_cls_ids_trn"])
    @assert isequal(cached[2], direct["sentence_cls_ids_val"])
    global checked += 1
end
fixture_checks = 0
mktempdir(@__DIR__) do folder
    valid = joinpath(folder, "valid.npz")
    NPZ.npzwrite(valid, Dict("sentence_cls_ids_trn" => Int64[1,2,1], "sentence_cls_ids_val" => Int64[2]))
    @assert tuning_cached_token_ids(valid,3,1,2) == (Int64[1,2,1],Int64[2])
    @assert tuning_cached_token_ids(valid,4,1,2) === nothing
    @assert tuning_cached_token_ids(valid,3,2,2) === nothing
    @assert tuning_cached_token_ids(valid,3,1,1) === nothing
    @assert tuning_cached_token_ids(joinpath(folder,"absent.npz"),3,1,2) === nothing
    corrupt = joinpath(folder,"corrupt.npz"); write(corrupt,"not an NPZ file")
    @assert tuning_cached_token_ids(corrupt,3,1,2) === nothing
    empty_val = joinpath(folder,"empty_val.npz")
    NPZ.npzwrite(empty_val,Dict("sentence_cls_ids_trn" => Int64[1,2,1]))
    @assert tuning_cached_token_ids(empty_val,3,0,2) == (Int64[1,2,1],Int64[])
    @assert tuning_cached_token_ids(empty_val,3,1,2) === nothing
    global fixture_checks = 8
end
out = Dict("cached_files_checked"=>checked, "exact_label_arrays_match"=>true,
           "fixture_cases_passed"=>fixture_checks,
           "scope"=>"Real cached labels plus hit/miss/shape/range/corruption/empty-validation cases; no embeddings, fitting or GPU execution.")
write(joinpath(@__DIR__,"CPU_CACHE_PASS.json"),pycall(pyimport("json").dumps,String,out;indent=2)*"\n")
println(out)
