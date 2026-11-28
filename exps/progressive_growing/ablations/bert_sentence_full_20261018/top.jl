using PyCall
using NPZ
using Printf
using Statistics: mean
using Random: MersenneTwister, randperm
using CUDA
using VariationalJuice

cd("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/LVD_for_wikitext/scripts")

top_data_tag() = ENV["PG_DATA_TAG"]

np = pyimport("numpy")

# KMeans helpers shared with parallel_PG_sentence.jl (needed for stale-cache
# recompute). kmeans.py lives in exps/progressive_growing/src/.
push!(PyVector(pyimport("sys")["path"]),
    "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/bert_sentence_full_20261018/src")

py"""
from kmeans import train_kmeans_model, pred_kmeans_clusters
"""

# ---------------------------------------------------------------------------
# Top-level PC training for *sentence-level* progressive growing.
#
# Separate from `progressive_growing_top.jl`, which targets the old
# position-wise wikitext setup (`parallel_PG.jl`: one single-token
# categorical var per position, `cluster_id = (pos-1)*indep + local`,
# pseudo data `[N, P, H]`, chain-HCLT over token positions).
#
# Sentence-level low-level (`exps/progressive_growing/parallel_PG_sentence.jl`)
# instead produces, per sentence-cluster `cid in 1:S`:
#   temp/temp_<ds>/final_pcs/pos{P}_token{K}_indep{S}_init{I}_final{F}/<cid>/
#     final_pc_<Feff>.jpc
# where each file holds a *multi-head* PC over whole sentences of token-
# cluster ids (`joined_hclt` over `P = max_sentence_len` vars with `K`
# categories). Token-cluster ids are *cid-specific* (per-cid, per-position
# FAISS KMeans, cache `global_indep_cls/clusters_<Keff>_token_pos<pos>_cid<cid>.npz`),
# so heads from different cids are only comparable after mapping to raw
# tokens via per-cid emissions:
#   fit_token_emissions -> compile_token_view -> get_token_pcs
# (copied below from `parallel_PG_sentence.jl:311-460`), evaluated with
# `mask_pads_to_missing` (`:293-305`) so pads contribute `log-prob 0`.
#
# This script therefore:
#   1. loads raw sentences (`data_train.npy`/`data_test.npy`, Int32) plus
#      `model_metadata.json` (`vocab_size`, `pad_token_id`),
#   2. reloads the sentence-cluster cache (`clusters_<S>_sentence.npz`) and,
#      per cid, the token-cluster caches + cluster-level `final_pc` to build
#      *token-level* PCs,
#   3. scores every top-level sentence under every global head to form pseudo
#      data `[N, 1, H_total]` (`H_total = sum over cids of #heads`),
#   4. trains a *single-var* top-level HCLT (one sentence var with `H_total`
#      hidden cats: `num_latents` mixtures over the heads + root sum, i.e. the
#      leaf branch of `customized_hclt_p2`; `edges2graphs([])` cannot build a
#      1-node CLT so we construct it directly),
#   5. normalizes bpd by *real* (non-pad) token counts.
# ---------------------------------------------------------------------------

py"""
import numpy as _np

def load_npy_asarray(path, dtype=None):
    a = _np.load(path, mmap_mode=None)
    if dtype is not None:
        a = _np.ascontiguousarray(a, dtype=dtype)
    return _np.ascontiguousarray(a)

def subset_token_pos_1based(a, idx, pos):
    # a is a 3D (num_sentences, num_positions, feat_dim) memmap;
    # idx is 1-based row ids, pos is a 1-based position.
    idx0 = _np.asarray(idx, dtype=_np.int64) - 1
    return _np.ascontiguousarray(a[idx0, int(pos) - 1, :], dtype=_np.float32)
"""

# --- text helpers (cf. parallel_PG_sentence.jl:293-309) --------------------

function mask_pads_to_missing(data::AbstractArray{<:Integer,2}, pad_id::Integer, vocab_size::Integer)
    out = Array{Union{Missing,Int32}}(undef, size(data))
    @inbounds for i in eachindex(data)
        v = Int(data[i])
        out[i] = (v == pad_id || v < 0 || v >= vocab_size) ? missing : Int32(v)
    end
    out
end

function count_real_tokens(data::AbstractArray{<:Integer,2}, pad_id::Integer, vocab_size::Integer)
    vec(sum((data .!= pad_id) .& (data .>= 0) .& (data .< vocab_size); dims=2))
end

# --- token emission mapping (cf. parallel_PG_sentence.jl:311-460) ----------

function fit_token_emissions(trn_data, trn_token_cids; num_token_clusters::Int,
        vocab_size::Int=151936, alpha::Real=1.0,
        backoff::Union{Nothing,AbstractVector}=nothing,
        pad_id::Union{Nothing,Integer}=nothing)
    @assert alpha >= 0.0 "emission smoothing alpha must be >= 0, got $(alpha)"
    positions::Int = size(trn_data, 2)
    @assert size(trn_token_cids, 2) == positions "raw training data should have the same amount of max token count in a sentence as token cluster training data"
    @assert size(trn_token_cids, 1) == size(trn_data, 1) "raw training data should have the same amount of examples as token cluster training data"

    backoff_vec::Vector{Float32} = if backoff !== nothing
        @assert length(backoff) == vocab_size "backoff length $(length(backoff)) != vocab_size $(vocab_size)"
        b = Float32.(backoff)
        sb = sum(b)
        sb > 0 ? b ./ sb : fill(Float32(1 / vocab_size), vocab_size)
    else
        glob = zeros(Float64, vocab_size)
        total = 0.0
        @inbounds for i in 1:size(trn_data, 1), pos in 1:positions
            tok = Int(trn_data[i, pos])
            (pad_id !== nothing && tok == pad_id) && continue
            idx = tok + 1
            (1 <= idx <= vocab_size) || continue
            glob[idx] += 1.0
            total += 1.0
        end
        total > 0 ? Float32.(glob ./ total) : fill(Float32(1 / vocab_size), vocab_size)
    end

    cid_zero_based::Bool = !isempty(trn_token_cids) && minimum(trn_token_cids) == 0

    token_emissions = Array{Float32,3}(undef, positions, num_token_clusters, vocab_size)
    counts = Vector{Float32}(undef, vocab_size)
    alpha32 = Float32(alpha)
    for pos = 1:positions
        for cid = 1:num_token_clusters
            fill!(counts, 0.0f0)
            n = 0
            @inbounds for i in 1:size(trn_data, 1)
                c = Int(trn_token_cids[i, pos]) + (cid_zero_based ? 1 : 0)
                c == cid || continue
                tok = Int(trn_data[i, pos])
                (pad_id !== nothing && tok == pad_id) && continue
                idx = tok + 1
                (1 <= idx <= vocab_size) || continue
                counts[idx] += 1.0f0
                n += 1
            end
            out = @view token_emissions[pos, cid, :]
            if n == 0
                out .= backoff_vec
                @inbounds for v in 1:vocab_size
                    out[v] = max(out[v], 1.0f-9)
                end
                out ./= sum(out)
            elseif alpha32 == 0.0f0
                s = Float32(n)
                @inbounds for v in 1:vocab_size
                    out[v] = counts[v] > 0 ? counts[v] / s : 1.0f-9
                end
                out ./= sum(out)
            else
                denom = Float32(n) + alpha32
                @inbounds for v in 1:vocab_size
                    out[v] = (counts[v] + alpha32 * backoff_vec[v]) / denom
                end
                @inbounds for v in 1:vocab_size
                    out[v] = max(out[v], 1.0f-9)
                end
                out ./= sum(out)
            end
        end
    end
    token_emissions
end

function compile_token_view(token_emissions::AbstractArray{Float32, 3}, pcs)
    positions, _, vocab_size = size(token_emissions)
    map(pcs) do pc
        by_var = Dict{Int,Vector}()
        foreach(pc) do n
            isinput(n) && push!(get!(by_var, randvar(n), []), n)
        end
        hclt_states_counts = [length(get(by_var, pos, [])) for pos in 1:positions]
        hclt_states_count = maximum(hclt_states_counts)
        @assert hclt_states_count >= 1 "head has no leaves left at any position"
        view = fill(Float32(1 / vocab_size), hclt_states_count, positions, vocab_size)
        for pos in 1:positions
            h_pos = hclt_states_counts[pos]
            h_pos == 0 && continue
            cluster_emissions = hcat([exp.(dist(l).logps) for l in by_var[pos]]...)
            view[1:h_pos, pos, :] .= cluster_emissions' * token_emissions[pos, :, :]
        end
        view
    end
end

function get_token_pcs(pcs, positions::Int, token_views)
    map(enumerate(pcs)) do (hi, pc)
        memo = Dict{ProbCircuit,ProbCircuit}()
        function rec(n::ProbCircuit)::ProbCircuit
            get!(memo, n) do
                if isinput(n)
                    PlainInputNode(randvar(n), Base.deepcopy(dist(n)))
                else
                    new_chs = map(rec, inputs(n))
                    if issum(n)
                        m = summate(new_chs)
                        m.params .= n.params
                        m
                    else
                        @assert ismul(n)
                        multiply(new_chs)
                    end
                end
            end
        end
        token_pc = rec(pc)
        leaf_nodes = Dict{Int,Vector}()
        foreach(token_pc) do n
            isinput(n) && push!(get!(leaf_nodes, randvar(n), []), n)
        end
        for pos in 1:positions
            @assert length(get(leaf_nodes, pos, [])) <= size(token_views[hi], 1) "pc leaf count exceeds token view rows at position $(pos)"
            for (h, leaf) in enumerate(get(leaf_nodes, pos, []))
                leaf.dist = Categorical(Vector{Float32}(log.(token_views[hi][h, pos, :])))
            end
        end
        token_pc
    end
end

# --- data / cache loading --------------------------------------------------

function _first_existing(paths)
    for p in paths
        isfile(p) && return p
    end
    nothing
end

function load_raw_sentence_data(data_root::String, dataset::String, n_tr::Integer, n_val::Integer, sample_seed::Integer=0)
    ddir = joinpath(data_root, "data_$(dataset)", top_data_tag())
    # Low-level sentence runs use data_train/test.npy under a 10M/ subdir,
    # older poswise runs use data_trn/val.npy directly. Accept both.
    trn_path = _first_existing([
        joinpath(ddir, "10M", "data_train.npy"),
        joinpath(ddir, "data_train.npy"),
        joinpath(ddir, "data_trn.npy"),
    ])
    val_path = _first_existing([
        joinpath(ddir, "10M", "data_test.npy"),
        joinpath(ddir, "data_test.npy"),
        joinpath(ddir, "data_val.npy"),
    ])
    (trn_path !== nothing && val_path !== nothing) ||
        error("Raw sentence data not found under $(ddir) (tried 10M/data_train.npy, data_train.npy, data_trn.npy).")
    full_trn = Int32.(Array(py"load_npy_asarray"(trn_path, np.int32)))
    full_val = Int32.(Array(py"load_npy_asarray"(val_path, np.int32)))
    @assert size(full_trn, 2) == size(full_val, 2) "train/val max sentence length mismatch"
    ntr = min(Int(n_tr), size(full_trn, 1))
    nva = min(Int(n_val), size(full_val, 1))
    # Shuffled (seeded, reproducible) subsets (2026-10-08): WikiText is
    # article-ordered, so first-N rows span few articles. Shuffle once here.
    rng = MersenneTwister(sample_seed)
    trn_perm = randperm(rng, size(full_trn, 1))
    val_perm = randperm(rng, size(full_val, 1))
    top_trn = Array(full_trn[trn_perm[1:ntr], :])
    top_val = nva > 0 ? Array(full_val[val_perm[1:nva], :]) : Array{Int32,2}(undef, 0, size(full_val, 2))
    full_trn, full_val, top_trn, top_val
end

function load_model_metadata(data_root::String, dataset::String)
    meta = _first_existing([
        joinpath(data_root, "data_$(dataset)", top_data_tag(), "model_metadata.json"),
        joinpath(data_root, "data_$(dataset)", top_data_tag(), "model_metadata.json"),
    ])
    meta !== nothing || error("missing model_metadata.json under $(joinpath(data_root, "data_$(dataset)"))")
    f = pyimport("builtins").open(meta, "r", encoding="utf-8")
    md = pyimport("json").load(f)
    f.close()
    Int(md["pad_token_id"]), Int(md["vocab_size"])
end

function load_sentence_cluster_cache(temp_root::String, dataset::String, num_sentence_clusters::Int)
    p = joinpath(temp_root, "temp_$(dataset)", "global_indep_cls",
        "clusters_$(num_sentence_clusters)_sentence_$(top_data_tag()).npz")
    isfile(p) || error("Sentence cluster cache not found: $(p). Run parallel_PG_sentence.jl first.")
    d = NPZ.npzread(p)
    trn = Int64.(d["sentence_cls_ids_trn"])
    val = haskey(d, "sentence_cls_ids_val") ? Int64.(d["sentence_cls_ids_val"]) : Int64[]
    p, trn, val
end

function load_token_cids_cache(temp_root::String, dataset::String, eff_k::Int, pos::Int, cid::Int, tag::String)
    # Mirrors kmeans() naming in parallel_PG_sentence.jl:56-60:
    # clusters_<K>_token_pos<pos>_cid<cid>.npz (keys sentence_cls_ids_trn/val).
    p = joinpath(temp_root, "temp_$(dataset)", "global_indep_cls",
        "clusters_$(eff_k)_token_pos$(pos)_$(tag).npz")
    isfile(p) || return nothing, nothing
    d = try
        NPZ.npzread(p)
    catch e
        @warn "Ignoring unreadable token cache $(p) ($(typeof(e))). Skipping cid $(cid)."
        return nothing, nothing
    end
    trn = Int32.(d["sentence_cls_ids_trn"])
    val = haskey(d, "sentence_cls_ids_val") ? Int32.(d["sentence_cls_ids_val"]) : Int32[]
    trn, val
end

# --- low-level PC collection ----------------------------------------------

function collect_sentence_pcs(; temp_root, dataset, task_identifier,
        num_sentence_clusters, num_final_clusters, sentence_trn_full, sentence_val_full)
    base = joinpath(temp_root, "temp_$(dataset)", "final_pcs", task_identifier)
    entries = []  # each: (cid, pcs::Vector, trn_weight_full, eff_final)
    full_trn_n = length(sentence_trn_full)
    for cid in 1:num_sentence_clusters
        w = sum(sentence_trn_full .== cid)
        w == 0 && continue
        eff_f = max(1, min(num_final_clusters, w))
        fp = joinpath(base, string(cid), "final_pc_$(eff_f).jpc")
        if !isfile(fp)
            error("Missing required low-level PC: $(fp)")
        end
        pcs = read_mhpc(fp)
        isempty(pcs) && error("Empty low-level PC for cid $(cid)")
        push!(entries, (cid, pcs, w, eff_f))
        println(@sprintf("  - sentence cid %3d: %d heads (weight %d)", cid, length(pcs), w))
    end
    isempty(entries) && error("No low-level sentence PCs found under $(base).")
    entries
end

function build_token_pcs_for_cid(; temp_root, dataset, cid, pcs, trn_weight_full,
        num_token_clusters, raw_full_trn, sentence_trn_full, sentence_val_full,
        num_positions, vocab_size, pad_token_id, token_emission_alpha,
        token_trn_features=nothing, token_val_features=nothing,
        force_retoken::Bool=false, num_sentence_clusters::Int=400)
    eff_k = max(1, min(num_token_clusters, trn_weight_full))
    # Same namespace rule as kmeans() in parallel_PG_sentence.jl: S=400 keeps
    # legacy names; other decompositions use cid<N>_s<S>. (2026-10-08)
    tag = (num_sentence_clusters == 400 ? "cid$(cid)" : "cid$(cid)_s$(num_sentence_clusters)") * "_d$(top_data_tag())"
    # Reload per-position token-cluster ids fitted on this cid's full data.
    # Self-heal like kmeans() in parallel_PG_sentence.jl: sent200/sent800
    # ablation arms share this cache namespace under a different sentence
    # decomposition, so entries may be missing or hold foreign rows. Recompute
    # (train/pred + overwrite, same npz format) instead of failing.
    trn_idx = findall(sentence_trn_full .== cid)
    val_idx = findall(sentence_val_full .== cid)
    @assert length(trn_idx) == trn_weight_full
    tok_trn = zeros(Int32, trn_weight_full, num_positions)
    for pos in 1:num_positions
        c_trn, _ = load_token_cids_cache(temp_root, dataset, eff_k, pos, cid, tag)
        if c_trn === nothing || length(c_trn) != trn_weight_full || force_retoken
            error("Missing or stale token cache for cid $(cid), pos $(pos); refusing to refit assignments under a trained PC")
            @warn "Recomputing token cache for cid $(cid) pos $(pos) (K=$(eff_k), cache=$(c_trn === nothing ? "missing" : length(c_trn)), weight=$(trn_weight_full), forced=$(force_retoken))."
            token_trn_features === nothing && error("Token cache unusable for cid $(cid) pos $(pos) and no token features available to recompute. Run parallel_PG_sentence.jl for this cid first.")
            f_trn = Array(py"subset_token_pos_1based"(token_trn_features, trn_idx, pos))
            f_val = isempty(val_idx) ? Array{Float32,2}(undef, 0, size(f_trn, 2)) : Array(py"subset_token_pos_1based"(token_val_features, val_idx, pos))
            centroids = py"train_kmeans_model"(f_trn, eff_k)
            fresh_trn = Int64.(py"pred_kmeans_clusters"(centroids, f_trn))
            fresh_val = isempty(val_idx) ? Int64[] : Int64.(py"pred_kmeans_clusters"(centroids, f_val))
            cp = joinpath(temp_root, "temp_$(dataset)", "global_indep_cls",
                "clusters_$(eff_k)_token_pos$(pos)_$(tag).npz")
            to_write = Dict{String,Any}("sentence_cls_ids_trn" => fresh_trn)
            if !isempty(fresh_val)
                to_write["sentence_cls_ids_val"] = fresh_val
            end
            NPZ.npzwrite(cp, to_write)
            c_trn = Int32.(fresh_trn)
            GC.gc()
        end
        tok_trn[:, pos] .= c_trn
    end
    raw_subset = Array(raw_full_trn[sentence_trn_full .== cid, :])
    @assert size(raw_subset, 1) == trn_weight_full
    # Guard against stale init_pcs built with a different K (cf. :678-690).
    for pc in pcs
        foreach(pc) do n
            if isinput(n) && length(dist(n).logps) != eff_k
                error("Stale cluster-level PC for cid $(cid): leaf cats != eff_k=$(eff_k). Rebuild low-level init_pcs with matching K.")
            end
        end
    end
    phi = fit_token_emissions(raw_subset, tok_trn;
        num_token_clusters=eff_k, vocab_size=vocab_size,
        alpha=token_emission_alpha, pad_id=pad_token_id)
    views = compile_token_view(phi, pcs)
    get_token_pcs(pcs, num_positions, views)
end

function build_sentence_top_pseudo_data(top_trn, top_val, entries, token_builder::Function,
        pad_token_id, vocab_size; ll_batch_size=64)
    n_tr = size(top_trn, 1)
    n_val = size(top_val, 1)
    h_total = sum(length(pcs) for (_, pcs, _, _) in entries)
    pseudo_trn = fill(Float32(-1.0f30), n_tr, 1, h_total)
    pseudo_val = fill(Float32(-1.0f30), max(n_val, 0), 1, h_total)
    trn_lens = count_real_tokens(top_trn, pad_token_id, vocab_size)
    val_lens = n_val > 0 ? count_real_tokens(top_val, pad_token_id, vocab_size) : Int[]

    data_trn_gpu = cu(mask_pads_to_missing(top_trn, pad_token_id, vocab_size))
    data_val_gpu = n_val > 0 ? cu(mask_pads_to_missing(top_val, pad_token_id, vocab_size)) : nothing

    offset = 1
    for (k, (cid, pcs, _, _)) in enumerate(entries)
        nh = length(pcs)
        # Built fresh per cid and dropped at the bottom of this iteration:
        # holding all 400 cids' vocab-leaf PCs (~3GB/cid) OOMs even at 130G.
        token_pcs = token_builder(k)
        @assert length(token_pcs) == nh
        t0 = time_ns()
        try
            mhbpc = CuMultiHeadBitsProbCircuit(token_pcs)
            lls_trn = Array(loglikelihoods(mhbpc, data_trn_gpu, nothing;
                batch_size=min(ll_batch_size, max(n_tr, 1))))
            pseudo_trn[:, 1, offset:offset+nh-1] .= Float32.(lls_trn)
            if n_val > 0
                lls_val = Array(loglikelihoods(mhbpc, data_val_gpu, nothing;
                    batch_size=min(ll_batch_size, max(n_val, 1))))
                pseudo_val[:, 1, offset:offset+nh-1] .= Float32.(lls_val)
            end
            tot_trn = sum(trn_lens)
            mean_ll = tot_trn > 0 ? sum(lls_trn) / length(lls_trn) : NaN
            te = (time_ns() - t0) / 1e9
            @printf("  - cid %3d: %d heads pseudo ok (mean LL/head %.2f, %.1fs)\n", cid, nh, mean_ll, te)
        catch e
            rethrow(e) # fail rather than silently score an incomplete mixture
            msg = sprint(showerror, e)
            @warn "Pseudo eval failed for cid $(cid) ($(typeof(e)): $(msg)); leaving -1e30 columns."
            if occursin("CUDA", msg) || occursin("CuError", string(typeof(e)))
                rethrow(e)  # CUDA context poisoned: further evals would all fail
            end
        end
        offset += nh
        token_pcs = nothing
        GC.gc()
        CUDA.reclaim()
    end
    CUDA.unsafe_free!(data_trn_gpu)
    data_val_gpu !== nothing && CUDA.unsafe_free!(data_val_gpu)
    GC.gc()
    CUDA.reclaim()
    pseudo_trn, pseudo_val, trn_lens, val_lens, h_total
end

# --- single-var top HCLT ----------------------------------------------------
# One sentence var with H_total hidden cats. Equivalent to the leaf branch of
# customized_hclt_p2: num_latents mixtures over the H_total head LLs + root.

function build_single_var_top_pc(num_hidden_cats::Int, num_latents::Int)
    num_hidden_cats >= 1 || error("need >=1 global heads for top-level PC")
    get_leaf_pcs_1var = begin
        map(1:num_hidden_cats) do idx
            ps = rand(Float32, num_hidden_cats) .* 0.01
            ps[idx] += 1.0
            ps ./= sum(ps)
            PlainInputNode(1, Categorical(log.(ps)))
        end
    end
    mixes = [summate(get_leaf_pcs_1var...) for _ in 1:num_latents]
    summate(mixes...)
end

# --- driver -----------------------------------------------------------------

function train_pg_top_level_sentence(; dataset="wikitext",
        data_root="", temp_root="",
        task_identifier="",
        num_sentence_clusters=400, num_token_clusters=200,
        num_init_clusters=2, num_final_clusters=4,
        num_latents=64, num_tr_samples=20_000, num_val_samples=5_000,
        batch_size=256, ll_batch_size=64, num_epochs1=10, num_epochs2=10,
        pseudocount=0.1, param_inertia1=0.9, param_inertia2=0.99,
        param_inertia3=0.999, token_emission_alpha=1.0, gpu=0)

    select_gpu(gpu)

    repo_exps = "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps"
    data_root = isempty(data_root) ? joinpath(repo_exps, "LVD_for_wikitext", "data") : data_root
    temp_root = isempty(temp_root) ? joinpath(repo_exps, "progressive_growing", "temp") : temp_root

    println("======= loading sentence data =======")
    println("  - data root: $(data_root)")
    println("  - temp root: $(temp_root)")
    sample_seed = parse_arg("--seed", 0, Int)
    top_tag = parse_arg("--top-tag", "", String)
    full_trn, full_val, top_trn, top_val =
        load_raw_sentence_data(data_root, dataset, num_tr_samples, num_val_samples, sample_seed)
    println("  - top sampling: shuffled (seed=$(sample_seed), top_tag='$(top_tag)')")
    pad_token_id, vocab_size = load_model_metadata(data_root, dataset)
    tokenfeat_trn_path = _first_existing([
        joinpath(data_root, "data_$(dataset)", top_data_tag(), "tokenfeat_train.npy"),
        joinpath(data_root, "data_$(dataset)", top_data_tag(), "tokenfeat_train.npy"),
    ])
    tokenfeat_val_path = _first_existing([
        joinpath(data_root, "data_$(dataset)", top_data_tag(), "tokenfeat_test.npy"),
        joinpath(data_root, "data_$(dataset)", top_data_tag(), "tokenfeat_test.npy"),
    ])
    (tokenfeat_trn_path !== nothing && tokenfeat_val_path !== nothing) ||
        error("Token embedding memmaps not found under $(joinpath(data_root, "data_$(dataset)")) (needed for stale-cache recompute).")
    token_trn_features = pyimport("numpy").load(tokenfeat_trn_path, mmap_mode="r")
    token_val_features = pyimport("numpy").load(tokenfeat_val_path, mmap_mode="r")
    # Cids whose token caches may hold rows from a foreign sentence
    # decomposition (sent200/sent800 arms share the cache namespace):
    # recompute unconditionally. Env: TOP_RETOKEN_CIDS="1,23,45".
    retoken_cids = Set{Int}()
    for s in split(get(ENV, "TOP_RETOKEN_CIDS", ""), ","; keepempty=false)
        push!(retoken_cids, parse(Int, strip(s)))
    end
    if !isempty(retoken_cids)
        println("  - force-recompute token caches for cids: $(sort(collect(retoken_cids)))")
    end
    num_positions = size(full_trn, 2)
    @printf("  - full train: %s val: %s | top train: %s val: %s positions: %d pad: %d vocab: %d\n",
        string(size(full_trn)), string(size(full_val)),
        string(size(top_trn)), string(size(top_val)),
        num_positions, pad_token_id, vocab_size)

    if isempty(task_identifier)
        task_identifier = "pos$(num_positions)_token$(num_token_clusters)_indep$(num_sentence_clusters)_init$(num_init_clusters)_final$(num_final_clusters)"
    end
    println("  - task identifier: $(task_identifier)")
    base_dir = joinpath(temp_root, "temp_$(dataset)")
    top_level_dir = joinpath(base_dir, "top_level_pcs")
    mkpath(top_level_dir)
    mkpath(joinpath(base_dir, "logs"))
    top_level_pc_fname = joinpath(top_level_dir, "$(task_identifier)_top$(top_tag).jpc")
    ll_file_name = joinpath(base_dir, "logs", "$(task_identifier)_top$(top_tag)_parallel.log")

    println("======= loading low-level sentence PCs =======")
    _, sentence_trn_full, sentence_val_full =
        load_sentence_cluster_cache(temp_root, dataset, num_sentence_clusters)
    length(sentence_trn_full) == size(full_trn, 1) ||
        error("Stale sentence cache ($(length(sentence_trn_full))) vs raw train ($(size(full_trn,1))). Delete temp_$(dataset)/global_indep_cls and rerun low-level.")
    entries = collect_sentence_pcs(; temp_root, dataset, task_identifier,
        num_sentence_clusters, num_final_clusters,
        sentence_trn_full, sentence_val_full)

    println("======= mapping heads to token level + pseudo eval (streamed) =======")
    # NOTE (2026-10-08): build+evaluate one cid at a time.  Each cid's token
    # PCs carry full-vocabulary leaves (~3GB/cid); accumulating all 400 cids
    # (as before) OOMs even at 130G.  Peak is now a single cid at a time.
    token_builder = function (k)
        (cid, pcs, w, _) = entries[k]
        println("  - cid $(cid): $(length(pcs)) heads, K_eff=$(max(1, min(num_token_clusters, w))) ...")
        t = @elapsed tok_pcs = build_token_pcs_for_cid(; temp_root, dataset, cid, pcs,
            trn_weight_full=w, num_token_clusters, raw_full_trn=full_trn,
            sentence_trn_full, sentence_val_full, num_positions, vocab_size,
            pad_token_id, token_emission_alpha=Float32(token_emission_alpha),
            token_trn_features, token_val_features,
            force_retoken=(cid in retoken_cids),
            num_sentence_clusters=num_sentence_clusters)
        println(@sprintf("    built (%.1fs): %d token heads", t, length(tok_pcs)))
        tok_pcs
    end

    println("======= generating sentence pseudo data =======")
    pseudo_trn, pseudo_val, trn_lens, val_lens, h_total = build_sentence_top_pseudo_data(
        top_trn, top_val, entries, token_builder, pad_token_id, vocab_size;
        ll_batch_size=ll_batch_size)
    println("> Total global low-level heads: $(h_total) <")
    # Release per-cid inputs (cluster PCs ~1.3GB + builder closure) before top training.
    token_builder = nothing
    entries = nothing
    GC.gc()
    CUDA.reclaim()

    println("======= constructing single-var top-level PC =======")
    print("> Constructing top-level PC (1 var x $(h_total) cats, $(num_latents) latents)...")
    t = @elapsed top_level_pc = build_single_var_top_pc(h_total, num_latents)
    init_parameters(top_level_pc; perturbation=0.4)
    @printf(" done (%.2fs)\n", t)

    print("> Moving PC to GPU...")
    t = @elapsed bpc = CuBitsProbCircuit(top_level_pc)
    @printf(" done (%.2fs)\n", t)

    trn_gpu = cu(pseudo_trn)
    val_gpu = size(pseudo_val, 1) > 0 ? cu(pseudo_val) : nothing
    em_bs = min(batch_size, max(size(pseudo_trn, 1), 1))

    println("> Training top-level PC...")
    mini_batch_em_with_reg(bpc, trn_gpu, num_epochs1;
        batch_size=em_bs, param_inertia=param_inertia1, param_inertia_end=param_inertia2,
        pseudocount=pseudocount, soft_reg=0.0, soft_reg_width=3, ent_reg=0.0,
        log_mode="plain", verbose=true,
        eval_dataset=(val_gpu === nothing ? nothing : val_gpu), eval_interval=3)
    mini_batch_em_with_reg(bpc, trn_gpu, num_epochs2;
        batch_size=em_bs, param_inertia=param_inertia2, param_inertia_end=param_inertia3,
        pseudocount=pseudocount, soft_reg=0.0, soft_reg_width=5, ent_reg=0.0,
        log_mode="plain", verbose=true,
        eval_dataset=(val_gpu === nothing ? nothing : val_gpu), eval_interval=3)
    update_parameters(bpc)

    # Eval: bpd per *real* token. Pseudo LLs already are full-sentence LLs, so
    # top LL is the sentence LL; divide by real-token counts.
    # NOTE: loglikelihood_probcat returns mean LL per example; convert:
    # total = mean_ll * N, bpd = -total/log2/total_tokens.
    tr_ll = loglikelihood_probcat(bpc, trn_gpu; batch_size=batch_size)
    n_tr_tok = sum(trn_lens)
    tr_bpd = n_tr_tok > 0 ? -(tr_ll * size(top_trn, 1)) / log(2.0) / n_tr_tok : NaN
    if val_gpu !== nothing && size(top_val, 1) > 0
        val_ll = loglikelihood_probcat(bpc, val_gpu; batch_size=batch_size)
        n_val_tok = sum(val_lens)
        val_bpd = n_val_tok > 0 ? -(val_ll * size(top_val, 1)) / log(2.0) / n_val_tok : NaN
    else
        val_bpd = NaN
    end
    @printf("  - top level sentence model: heads %d - train bpd: %.4f - val bpd: %.4f\n",
        h_total, tr_bpd, val_bpd)

    write(top_level_pc_fname, top_level_pc)
    println("> Stored top-level PC at $(top_level_pc_fname)")

    open(ll_file_name, "a") do io
        write(io, @sprintf("\n ====== Wikitext-sentence top level bpd: heads %d - (train %.4f, val %.4f) task %s ====== \n",
            h_total, tr_bpd, val_bpd, task_identifier))
    end
end

function parse_arg(flag, default, T)
    idx = findfirst(==(flag), ARGS)
    idx === nothing && return default
    idx == length(ARGS) && error("Missing value for $(flag)")
    T == String ? ARGS[idx+1] : parse(T, ARGS[idx+1])
end

if abspath(PROGRAM_FILE) == @__FILE__
    train_pg_top_level_sentence(
        dataset = parse_arg("--dataset", "wikitext", String),
        data_root = parse_arg("--data-root", "", String),
        temp_root = parse_arg("--temp-root", "", String),
        task_identifier = parse_arg("--task-identifier", "", String),
        num_sentence_clusters = parse_arg("--num-sentence-clusters", 400, Int),
        num_token_clusters = parse_arg("--num-token-clusters", 200, Int),
        num_init_clusters = parse_arg("--num-init-clusters", 2, Int),
        num_final_clusters = parse_arg("--num-final-clusters", 4, Int),
        num_latents = parse_arg("--num-latents", 64, Int),
        num_tr_samples = parse_arg("--num-tr-samples", 20_000, Int),
        num_val_samples = parse_arg("--num-val-samples", 5_000, Int),
        batch_size = parse_arg("--batch-size", 256, Int),
        ll_batch_size = parse_arg("--ll-batch-size", 64, Int),
        num_epochs1 = parse_arg("--num-epochs1", 10, Int),
        num_epochs2 = parse_arg("--num-epochs2", 10, Int),
        token_emission_alpha = parse_arg("--token-emission-alpha", 1.0, Float64),
        gpu = parse_arg("--gpu", 0, Int),
    )
end
