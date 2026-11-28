using CUDA
using NPZ
using Printf
using ProbabilisticCircuits: PCs

# Reuse production code without running main()
include("parallel_PG_sentence.jl")

cid = parse(Int, ARGS[1])
dataset_label = "wikitext"
task_identifier = "pos50_token20_indep50_init2_final4"

println("CUDA device: ", CUDA.device(), " / ", CUDA.name(CUDA.device()))
CUDA.memory_status()

base_path = ENV["BASE_PATH"]
data_dir = "$(base_path)/exps/LVD_for_wikitext/data/data_wikitext"

metadata_path = joinpath("..", "LVD_for_wikitext", "data", "data_wikitext", "model_metadata.json")
metadata_file = pyimport("builtins").open(metadata_path, "r", encoding="utf-8")
metadata = pyimport("json").load(metadata_file)
metadata_file.close()
pad_token_id = Int(metadata["pad_token_id"])
vocab_size = Int(metadata["vocab_size"])
println("pad=$pad_token_id vocab=$vocab_size")

trn_data = Int32.(Array(py"load_npy_asarray"(joinpath(data_dir, "data_train.npy"), np.int32)))
val_data = Int32.(Array(py"load_npy_asarray"(joinpath(data_dir, "data_test.npy"), np.int32)))
sentence_trn_features = Float32.(Array(py"load_npy_asarray"(joinpath(data_dir, "sentencefeat_train.npy"), np.float32)))
sentence_val_features = Float32.(Array(py"load_npy_asarray"(joinpath(data_dir, "sentencefeat_test.npy"), np.float32)))
sentence_cid_trn, sentence_cid_val = kmeans(sentence_trn_features, sentence_val_features, 50, dataset_label, "sentence")
trn_filter = (sentence_cid_trn .== cid)
val_filter = (sentence_cid_val .== cid)
raw_trn = trn_data[trn_filter, :]
raw_val = val_data[val_filter, :]
num_token_positions = size(raw_trn, 2)
println("cid=$cid trn=$(size(raw_trn,1)) val=$(size(raw_val,1)) pos=$num_token_positions")
println("raw trn min/max: $(minimum(raw_trn))/$(maximum(raw_trn))")
flush(stdout)

trn_weight = size(raw_trn, 1)
effective_token_clusters = max(1, min(20, trn_weight))
trn_token_cids = zeros(Int32, size(raw_trn, 1), num_token_positions)
for pos = 1:num_token_positions
    cf = "temp/temp_$(dataset_label)/global_indep_cls/clusters_$(effective_token_clusters)_token_pos$(pos)_cid$(cid).npz"
    d = NPZ.npzread(cf)
    trn_token_cids[:, pos] .= Int32.(d["sentence_cls_ids_trn"])
end
println("token_cids trn min/max: $(minimum(trn_token_cids))/$(maximum(trn_token_cids))")
trn_token_cids0 = Int32.(trn_token_cids) .- Int32(1)
flush(stdout)

pcs = read_mhpc("temp/temp_$(dataset_label)/final_pcs/$(task_identifier)/$(cid)/final_pc_4.jpc")
println("loaded $(length(pcs)) heads")
flush(stdout)

println("== stage 1: fit_token_emissions ==")
token_emissions = fit_token_emissions(raw_trn, trn_token_cids0;
    num_token_clusters=effective_token_clusters, vocab_size=vocab_size, alpha=1.0, pad_id=pad_token_id)
println("emissions size: ", size(token_emissions), " min=", minimum(token_emissions), " max=", maximum(token_emissions))
println("nonfinite count: ", count(!isfinite, token_emissions))
flush(stdout)

println("== stage 2: compile_token_view ==")
token_views = compile_token_view(token_emissions, pcs)
for (hi, v) in enumerate(token_views)
    println("head $hi view size: ", size(v))
end
flush(stdout)

println("== stage 3: mask + cu ==")
data_gpu_trn = cu(mask_pads_to_missing(raw_trn, pad_token_id, vocab_size))
CUDA.synchronize()
println("masked+cu ok: ", size(data_gpu_trn), " eltype=", eltype(data_gpu_trn))
CUDA.memory_status()
flush(stdout)

println("== stage 4: get_token_pcs ==")
token_pcs = get_token_pcs(pcs, num_token_positions, token_views)
using ProbabilisticCircuits: isinput, randvar
for (hi, pc) in enumerate(token_pcs)
    nleaf = 0
    mincats = typemax(Int)
    maxcats = 0
    foreach(pc) do n
        if isinput(n)
            nleaf += 1
            c = length(dist(n).logps)
            mincats = min(mincats, c)
            maxcats = max(maxcats, c)
        end
    end
    println("token_pc $hi: leaves=$nleaf cats=[$mincats,$maxcats]")
end
flush(stdout)

println("== stage 5: CuMultiHeadBitsProbCircuit ==")
mhbpc_tok = CuMultiHeadBitsProbCircuit(token_pcs)
CUDA.synchronize()
println("bpc nodes=$(length(mhbpc_tok.bpc.nodes)) heap_len=$(length(mhbpc_tok.bpc.heap)) nroots=$(length(mhbpc_tok.root_ids))")
CUDA.memory_status()
flush(stdout)

println("== stage 7: manual init kernel + per-layer sync (batch=1:1) ==")
try
    bpc = mhbpc_tok.bpc
    num_nodes = length(bpc.nodes)
    mars = VariationalJuice.prep_memory(nothing, (1, num_nodes), (false, true))
    batch = 1:1
    VariationalJuice.init_mar!_with_reg(mars, bpc, data_gpu_trn, batch; mine=2, maxe=32, soft_reg=0.0f0, soft_reg_width=1)
    CUDA.synchronize()
    println("init kernel ok")
    flush(stdout)
    layer_start = 1
    for (li, layer_end) in enumerate(bpc.edge_layers_up.ends)
        PCs.layer_up(mars, bpc, layer_start, layer_end, length(batch);
            mine=2, maxe=32, sum_agg_func=(x::Float32, y::Float32) -> PCs.logsumexp(x, y), debug=false)
        CUDA.synchronize()
        layer_start = layer_end + 1
    end
    println("all $(length(bpc.edge_layers_up.ends)) layers ok")
catch e
    println("FAILED in stage 7: ", typeof(e), " ", sprint(showerror, e)[1:min(500, end)])
    try
        println(Base.catch_backtrace()[1:min(15, end)])
    catch
    end
end
flush(stdout)

for bs in (256, 64, 1)
    println("== stage 6: loglikelihoods train batch_size=$bs ==")
    try
        lls = VariationalJuice.loglikelihoods(mhbpc_tok, data_gpu_trn, nothing; batch_size=min(bs, size(data_gpu_trn, 1)))
        CUDA.synchronize()
        h = Array(lls)
        println("ok: size=", size(h), " mean=", sum(h)/length(h), " nonfinite=", count(!isfinite, h))
    catch e
        println("FAILED at batch_size=$bs: ", typeof(e), " ", sprint(showerror, e)[1:min(300, end)])
    end
    flush(stdout)
end

println("== stage 8: heap index audit (CPU) ==")
try
    heap_len = length(mhbpc_tok.bpc.heap)
    maxidx = 0
    maxinfo = ("", 0, 0)
    nbitsin = 0
    for n in mhbpc_tok.bpc.nodes
        if n isa ProbabilisticCircuits.BitsInput
            nbitsin += 1
            d = n.dist
            hs = Int(d.heap_start)
            nc = Int(d.num_cats)
            if hs + nc - 1 > maxidx
                maxidx = hs + nc - 1
                maxinfo = ("var$(Int(n.variable))", hs, nc)
            end
        end
    end
    println("bits inputs=$nbitsin heap_len=$heap_len max_needed_idx=$maxidx at $maxinfo INT32_MAX=$(typemax(Int32))")
    println("heap_len > INT32_MAX: ", heap_len > typemax(Int32), " | maxidx >= 2^31: ", maxidx >= 2^31)
catch e
    println("FAILED in stage 8: ", typeof(e), " ", sprint(showerror, e)[1:min(300, end)])
end
flush(stdout)
println("DONE")
