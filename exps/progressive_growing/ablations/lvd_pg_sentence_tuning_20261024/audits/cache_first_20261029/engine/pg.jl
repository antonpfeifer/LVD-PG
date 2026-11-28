using Core: EvalInto
using PyCall
using NPZ
using Printf
using Statistics: mean
using VariationalJuice
using Random
using CUDA
Base.include(VariationalJuice, "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/reference/ablations/bert_sentence_full_20261018/repair/grow_heads_exact.jl")
include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/reference/ablations/recovery_20261024/checkpoint_io.jl")
include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/evidence.jl")

cd(ENV["TUNE_WORK"])
include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/reference/model/split.jl")
include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/reference/model/evaluation_result.jl")
include("/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/reference/model/pg_config.jl")
push!(PyVector(pyimport("sys")["path"]), "/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/engine/src")

py"""
from kmeans import train_kmeans_model, pred_kmeans_clusters
import numpy as _np

def subset_rows_1based(a, idx):
    # idx comes from Julia's findall, so it is 1-based.
    # Cast to float32 (mirrors subset_token_pos_1based): sentence feats are
    # stored as float16, and small-float32 is the proven Julia/PyCall path.
    idx0 = _np.asarray(idx, dtype=_np.int64) - 1
    return _np.ascontiguousarray(a[idx0, :], dtype=_np.float32)

def subset_token_pos_1based(a, idx, pos):
    # a is a 3D (num_sentences, num_positions, feat_dim) memmap;
    # idx is 1-based row ids, pos is a 1-based position.
    idx0 = _np.asarray(idx, dtype=_np.int64) - 1
    return _np.ascontiguousarray(a[idx0, int(pos) - 1, :], dtype=_np.float32)

def load_npy_asarray(path, dtype=None):
    # Load a (small) .npy fully into RAM as a plain ndarray.
    # The plain Array(...) conversion in Julia cannot express the dtype,
    # so cast here in numpy where needed.
    a = _np.load(path, mmap_mode=None)
    if dtype is not None:
        a = _np.ascontiguousarray(a, dtype=dtype)
    return _np.ascontiguousarray(a)

def load_npy_mmap(path):
    # Zero-copy handle for HUGE .npy files (e.g. 41GB sentence feats):
    # pages stay in kernel cache and only touched subsets materialize.
    # Use with subset_*_1based + small Array() conversions, never Array()
    # on the whole handle (that triples RAM and OOMs multi-worker jobs).
    return _np.load(path, mmap_mode="r")

def py_nrows(a):
    return int(a.shape[0])

def py_ncols(a):
    return int(a.shape[1])
"""

np = pyimport("numpy")

function unlocked_kmeans(trn_features, val_features, num_independent_clusters::Int, dataset, level, position::Union{Int,Nothing}=nothing; cache_tag::String="")
    # Perform global KMeans clustering
    # cache_tag isolates per-task caches: per-sentence-cid token clustering must
    # not share one global cache file across cids (wrong sizes on reload).
    tag = isempty(cache_tag) ? "" : "_$(cache_tag)"
    cls_file_name = "temp/temp_$(dataset)/global_indep_cls/clusters_$(num_independent_clusters)_$(level)$(position != nothing ? "_pos$(position)" : "")$(tag).npz"
    if !isdir("temp/temp_$(dataset)/global_indep_cls")
        mkpath("temp/temp_$(dataset)/global_indep_cls")
    end
    data = if isfile(cls_file_name)
        println("> Loaded global cluster ids")
        try
            NPZ.npzread(cls_file_name)
        catch e
            # Unreadable cache (e.g. NPZ.jl cannot read zero-length arrays
            # written for clusters with no validation samples, or a file
            # truncated by a killed job): drop it and recompute below.
            @warn "Ignoring unreadable kmeans cache $(cls_file_name) ($(typeof(e))). Recomputing."
            rm(cls_file_name; force=true)
            nothing
        end
    else
        nothing
    end
    if data === nothing
        print("> Global clustering into $(num_independent_clusters) clusters... ")
        t = @elapsed begin
            centroids = py"train_kmeans_model"(trn_features, num_independent_clusters)
            cls_ids_trn = Int64.(py"pred_kmeans_clusters"(centroids, trn_features))
            cls_ids_val = Int64.(py"pred_kmeans_clusters"(centroids, val_features))
        end
        println(@sprintf("done (%.2fs)", t))
        flush(stdout)
        GC.gc()

        # NPZ.jl cannot read back zero-length arrays (clusters with no
        # validation samples), so omit an empty val entry on write.
        to_write = Dict{String,Any}("sentence_cls_ids_trn" => cls_ids_trn)
        if !isempty(cls_ids_val)
            to_write["sentence_cls_ids_val"] = cls_ids_val
        end
        NPZ.npzwrite(cls_file_name, to_write)
    else
        cls_ids_trn = data["sentence_cls_ids_trn"]
        cls_ids_val = get(data, "sentence_cls_ids_val", Int64[])
    end
    if length(cls_ids_trn) != py"py_nrows"(trn_features) || (!isempty(cls_ids_val) && length(cls_ids_val) != py"py_nrows"(val_features))
        # Stale cache guard: dataset grew from 80k/20k to 8M/2M without
        # invalidating the cache. Reject silently-mismatched lengths here
        # instead of failing later with a BoundsError on trn_data[filter, :].
        # (Lengths via numpy: features may be zero-copy memmaps, not Arrays.)
        @warn "Ignoring stale kmeans cache $(cls_file_name) (cache trn=$(length(cls_ids_trn))/val=$(length(cls_ids_val)) vs data trn=$(py"py_nrows"(trn_features))/val=$(py"py_nrows"(val_features))). Recomputing."
        rm(cls_file_name; force=true)
        print("> Global clustering into $(num_independent_clusters) clusters... ")
        t = @elapsed begin
            centroids = py"train_kmeans_model"(trn_features, num_independent_clusters)
            cls_ids_trn = Int64.(py"pred_kmeans_clusters"(centroids, trn_features))
            cls_ids_val = Int64.(py"pred_kmeans_clusters"(centroids, val_features))
        end
        println(@sprintf("done (%.2fs)", t))
        GC.gc()
        to_write = Dict{String,Any}("sentence_cls_ids_trn" => cls_ids_trn)
        if !isempty(cls_ids_val)
            to_write["sentence_cls_ids_val"] = cls_ids_val
        end
        NPZ.npzwrite(cls_file_name, to_write)
    end
    return cls_ids_trn, cls_ids_val
end

function kmeans(args...; kwargs...)
    lock_path = joinpath(pwd(), "temp/temp_wikitext/global_indep_cls/LOCK")
    mkpath(dirname(lock_path))
    handle = pyimport("builtins").open(lock_path, "a")
    pyimport("fcntl").flock(handle, 2)
    try
        return unlocked_kmeans(args...; kwargs...)
    finally
        pyimport("fcntl").flock(handle, 8)
        handle.close()
    end
end

# Pure cache lookup: never reads embeddings, fits labels, or mutates a cache.
function tuning_cached_token_ids(path::String, ntr::Int, nva::Int, k::Int)
    handle = pyimport("builtins").open(joinpath(dirname(path), "LOCK"), "a")
    pyimport("fcntl").flock(handle, 2)
    try
        isfile(path) || return nothing
        data = try
            NPZ.npzread(path)
        catch
            return nothing
        end
        tr = get(data, "sentence_cls_ids_trn", nothing)
        va = get(data, "sentence_cls_ids_val", Int64[])
        tr === nothing && return nothing
        (ndims(tr) == 1 && ndims(va) == 1) || return nothing
        (length(tr) == ntr && length(va) == nva) || return nothing
        all(x -> x isa Integer && 1 <= x <= k, tr) || return nothing
        all(x -> x isa Integer && 1 <= x <= k, va) || return nothing
        return tr, va
    finally
        pyimport("fcntl").flock(handle, 8)
        handle.close()
    end
end

function main(; dataset, start_cid, end_cid, pg_config::ProgressiveGrowingConfig,
        abl_cids::Vector{Int}=Int[], abl_tag::String="", abl_spec::String="",
        data_tag::String="10M")
    base_path = ENV["BASE_PATH"]
    data_dir = "$(base_path)/exps/LVD_for_wikitext/data/data_$(dataset)/$(data_tag)"
    # Namespace for all data-derived caches/artifacts. "10M" keeps legacy
    # names so existing production caches stay valid; any other tag isolates
    # sentence/token kmeans caches and final PCs from the 10M ones.
    cache_ns = data_tag == "10M" ? "" : data_tag
    # NOTE: PyCall does not define the typed constructor Array{T}(::PyObject),
    # so cast the dtype in numpy and convert with the plain Array(::PyObject).
    # data_*.npy and sentencefeat_*.npy are small enough to live in RAM, while
    # tokenfeat_*.npy is ~31GB/7.7GB and therefore stays a numpy memmap
    # (PyObject); per-cluster/per-position subsets are materialized on demand
    # via subset_*_1based below.
    # sentencefeat_*.npy (41GB float16) likewise stays a memmap PyObject:
    # a full Float32 Array() copy costs 82GB per worker (triple-buffered
    # ~205GB transient) and OOMs multi-worker jobs. All downstream uses go
    # through small per-cid subsets (float32-cast in subset_rows_1based).
    trn_data = Int32.(Array(py"load_npy_asarray"(joinpath(data_dir, "data_train.npy"), np.int32)))
    val_data = Int32.(Array(py"load_npy_asarray"(joinpath(data_dir, "data_test.npy"), np.int32)))
    sentence_trn_features = py"load_npy_mmap"(joinpath(data_dir, "sentencefeat_train.npy"))
    sentence_val_features = py"load_npy_mmap"(joinpath(data_dir, "sentencefeat_test.npy"))
    token_trn_features = np.load(joinpath(data_dir, "tokenfeat_train.npy"), mmap_mode="r")
    token_val_features = np.load(joinpath(data_dir, "tokenfeat_test.npy"), mmap_mode="r")

    @assert size(trn_data, 1) == py"py_nrows"(sentence_trn_features) == py"py_nrows"(token_trn_features) "the number of training examples (sentences) for sentence and token features, as well as raw training data should be the same"
    @assert size(val_data, 1) == py"py_nrows"(sentence_val_features) == py"py_nrows"(token_val_features) "the number of validation examples (sentences) for sentence and token features, as well as raw validation data should be the same"

    @assert size(trn_data, 2) == py"py_ncols"(token_trn_features) "the number of token positions (max sentence size) should be the same for raw token data and annotated token data"

    # Pad id for dynK real-token counts. Falls back to full row counts if the
    # metadata is missing (main must never fail on this).
    main_pad_id = try
        _mf = pyimport("builtins").open(joinpath(data_dir, "model_metadata.json"), "r", encoding="utf-8")
        _md = pyimport("json").load(_mf)
        _mf.close()
        Int(_md["pad_token_id"])
    catch e
        @warn "adaptive-K pad id unavailable ($(typeof(e))); using row counts"
        nothing
    end

    sentence_cid_trn, sentence_cid_val = kmeans(sentence_trn_features, sentence_val_features, pg_config.num_sentence_clusters, dataset, "sentence"; cache_tag=cache_ns)

    # Resolve which cids to run: explicit list wins; "auto" picks ~10 cids
    # spanning the weight deciles (for decompositions whose ids/weights are
    # unknown upfront, e.g. PG_SENT_CLUSTERS != 400); otherwise the range.
    run_cids = if !isempty(abl_cids)
        abl_cids
    elseif abl_spec == "auto"
        maxcid = maximum(sentence_cid_trn)
        hist = zeros(Int, maxcid)
        for c in sentence_cid_trn
            hist[c] += 1
        end
        nonempty = [c for c in 1:maxcid if hist[c] > 0]
        n_pick = min(10, length(nonempty))
        idxs = unique(round.(Int, range(1, length(nonempty); length=n_pick)))
        picked = nonempty[idxs]
        println("auto cids (n=$(length(picked))): $(picked) weights: $(hist[picked])")
        flush(stdout)
        picked
    else
        collect(start_cid:end_cid)
    end

    num_token_positions = size(trn_data, 2) # aka max_sentence_size

    task_identifier = "pos$(num_token_positions)_token$(pg_config.num_token_clusters)_indep$(pg_config.num_sentence_clusters)_init$(pg_config.num_init_clusters)_final$(pg_config.num_final_clusters)"
    if cache_ns != ""
        task_identifier = "d$(cache_ns)_$(task_identifier)"
    end
    if pg_config.use_feature_hclt
        task_identifier = "$(task_identifier)_featHCLT"
    end
    if pg_config.use_restricted_vocab
        task_identifier = "$(task_identifier)_rvocab"
    end
    if pg_config.use_direct_tokens
        task_identifier = "$(task_identifier)_dtok"
    end
    if pg_config.adaptive_k
        task_identifier = "$(task_identifier)_dynK$(pg_config.min_pts_per_centroid)"
    end
    if pg_config.head_phi
        task_identifier = "$(task_identifier)_headphi"
    end
    if pg_config.post_estep
        task_identifier = "$(task_identifier)_postestep$(pg_config.post_iters)"
        if pg_config.tokem_epochs > 0
            task_identifier = "$(task_identifier)_tokem$(pg_config.tokem_epochs)"
        end
    end
    println("PG flags: adaptive_k=$(pg_config.adaptive_k) min_pts=$(pg_config.min_pts_per_centroid) head_phi=$(pg_config.head_phi) post_estep=$(pg_config.post_estep) post_iters=$(pg_config.post_iters) tokem_epochs=$(pg_config.tokem_epochs)")
    if !isempty(abl_tag)
        # Namespaced artifacts: ablations must not collide with production
        # (or each other) when only non-identifier knobs differ.
        task_identifier = "$(task_identifier)_abl_$(abl_tag)"
    end
    ll_file_name = "temp/temp_$(dataset)/logs/$(task_identifier)_parallel.log"
    if !isdir("temp/temp_$(dataset)/logs")
        mkpath("temp/temp_$(dataset)/logs")
    end
    total_trn_bpd = 0.0
    total_val_bpd = 0.0
    val_bpd_count = 0
    for cid in run_cids # iteration durch satz-cluster
        Random.seed!(parse(Int, get(ENV, "TUNE_SEED", "0")) + cid)
        CUDA.seed!(parse(Int, get(ENV, "TUNE_SEED", "0")) + cid)
        println(">>> Progressive growing #$(cid) <<<")
        flush(stdout)
        trn_filter = (sentence_cid_trn .== cid) # sentence indixes with current sentence cid
        val_filter = (sentence_cid_val .== cid)

        if get(ENV,"TUNE_SMOKE","0")=="1"
            ti=findall(trn_filter);vi=findall(val_filter)
            trn_filter .= false;val_filter .= false
            trn_filter[ti[1:min(256,length(ti))]] .= true
            val_filter[vi[1:min(32,length(vi))]] .= true
        end
        trn_weight = size(trn_data[trn_filter, :], 1) # number of training samples to be considered
        val_weight = size(val_data[val_filter, :], 1)

        println("tr_weight: $(trn_weight) ts_weight: $(val_weight)")

        if trn_weight == 0
            println(">>> Empty cluster #$(cid); skipping <<<")
            continue
        end
        if trn_weight < pg_config.min_cid_size
            println(">>> Skipping tiny cluster #$(cid) (trn $(trn_weight) < min $(pg_config.min_cid_size)) <<<")
            continue
        end

        # Done-check BEFORE token clustering: the per-position FAISS runs
        # below cost hours per cid, so skipped cids must not pay them.
        # (A cid counts as done only if its final token-level evaluation was
        # logged: the cluster-level final_pc is written *before* the token
        # eval, so a crash there would otherwise leave the cid permanently
        # skipped with no token results.)
        effective_final_clusters = max(1, min(pg_config.num_final_clusters, trn_weight))
        final_pc_fname = "temp/temp_$(dataset)/final_pcs/$(task_identifier)/$(cid)/final_pc_$(effective_final_clusters).jpc"
        token_log_fname = "temp/temp_$(dataset)/logs/$(task_identifier)/tokens/$(cid).log"
        if isfile(final_pc_fname) && isfile(token_log_fname) && isfile(joinpath(ENV["TUNE_WORK"], "evidence", "$(cid).npz"))
            println(">>> Existing mhpc #$(cid) <<<")
            continue
        end
        if isfile(final_pc_fname) && !isfile(token_log_fname)
            # Stale partial artifact: the in-loop checkpoint logic only
            # breaks out once the final_pc is *written*; resuming with the
            # file present would grow the circuit through all iterations
            # (tens of thousands of nodes) and blow up the token tail.
            # Force a clean rerun instead (init_pc is kept).
            println(">>> Removing stale final_pc #$(cid) (token eval missing); rerunning <<<")
            rm(final_pc_fname)
        end

        # CLUSTER TOKENS
        # token_*_features are numpy memmap PyObjects: index them in Python
        # with explicit 1-based row ids (PyCall cannot index them with Julia
        # BitVectors), then convert only the small per-cluster subset.
        trn_idx = findall(trn_filter)
        val_idx = findall(val_filter)

        # FAISS KMeans requires n_examples >= n_clusters. Sentence clusters are
        # highly imbalanced (some have < 10 of 80000 sentences), so cap the
        # per-position token clusters at the cid's training weight.
        # dynK arm (PG_ADAPTIVE_K=1): cap per position by real (non-pad)
        # token counts, enforcing min_pts_per_centroid sentences per
        # centroid. Legacy path keeps one K for all positions.
        pos_token_keffs = if pg_config.adaptive_k
            keffs = Vector{Int}(undef, num_token_positions)
            for _pos in 1:num_token_positions
                npos = main_pad_id === nothing ? trn_weight :
                    sum(trn_data[trn_filter, _pos] .!= main_pad_id)
                keffs[_pos] = max(1, min(pg_config.num_token_clusters,
                    max(1, npos ÷ max(1, pg_config.min_pts_per_centroid))))
            end
            println(">>> Adaptive K cid $(cid): range $(minimum(keffs))..$(maximum(keffs)) (K=$(pg_config.num_token_clusters), W=$(trn_weight), min_pts=$(pg_config.min_pts_per_centroid)) <<<")
            keffs
        else
            fill(max(1, min(pg_config.num_token_clusters, trn_weight)), num_token_positions)
        end
        effective_token_clusters = maximum(pos_token_keffs)

        token_cids_trn = zeros(Int32, trn_weight, num_token_positions)
        token_cids_val = zeros(Int32, val_weight, num_token_positions)

        # Direct-token mode trains on actual token ids: skip the per-position
        # FAISS token clustering entirely (saves hours per cid); the zeros
        # above are unused dummies.
        if !pg_config.use_direct_tokens
        for pos = 1:num_token_positions
            # Namespace token caches by sentence decomposition (2026-10-08):
            # arms with PG_SENT_CLUSTERS != 400 share cid ids with production
            # but hold different rows per cid; without this they overwrite
            # each other's caches. S=400 keeps legacy names so the existing
            # ~20k production caches stay valid.
            token_cache_tag = pg_config.num_sentence_clusters == 400 ? "cid$(cid)" :
                "cid$(cid)_s$(pg_config.num_sentence_clusters)"
            if cache_ns != ""
                token_cache_tag = "$(token_cache_tag)_d$(cache_ns)"
            end
            cache_file = "temp/temp_$(dataset)/global_indep_cls/clusters_$(pos_token_keffs[pos])_token_pos$(pos)_$(token_cache_tag).npz"
            cached = tuning_cached_token_ids(cache_file, trn_weight, val_weight, pos_token_keffs[pos])
            if cached === nothing
                @assert get(ENV,"TUNE_CACHE_ASSERT_HIT","0") != "1" "Expected cache hit before embedding reads"
                tokens_cid_pos_trn_features = Array(py"subset_token_pos_1based"(token_trn_features, trn_idx, pos))
                tokens_cid_pos_val_features = Array(py"subset_token_pos_1based"(token_val_features, val_idx, pos))
                pos_cids_trn, pos_cids_val = kmeans(tokens_cid_pos_trn_features, tokens_cid_pos_val_features, pos_token_keffs[pos], dataset, "token", pos; cache_tag=token_cache_tag)
            else
                pos_cids_trn, pos_cids_val = cached
                println("Token cache hit before feature access: cid $(cid), position $(pos)")
            end

            token_cids_trn[:, pos] .= pos_cids_trn
            token_cids_val[:, pos] .= pos_cids_val
        end
        end # if !use_direct_tokens

        # sentence_*_features are normal Julia Arrays here, so plain indexing
        # would do; keep the Python path (same as parallel_PG.jl) to stay
        # consistent with the memmap workflow.
        trn_features_subset = Array(py"subset_rows_1based"(sentence_trn_features, trn_idx))
        val_features_subset = Array(py"subset_rows_1based"(sentence_val_features, val_idx))
        tok_feat_subsets = if pg_config.use_feature_hclt
            tok_trn = Array(py"subset_rows_1based"(token_trn_features, trn_idx))
            tok_val = Array(py"subset_rows_1based"(token_val_features, val_idx))
            (tok_trn, tok_val)
        else
            nothing
        end

        # Downstream structures (HCLT num_cats, token emissions, asserts) must
        # use the capped cluster count so tiny cids stay consistent.
        cid_config = ProgressiveGrowingConfig(
            effective_token_clusters,
            pg_config.num_sentence_clusters,
            pg_config.num_hclt_latents,
            pg_config.num_init_clusters,
            pg_config.num_final_clusters,
            pg_config.batch_size,
            pg_config.max_grow_frac,
            pg_config.prune_threshold,
            pg_config.token_emission_alpha;
            em_epochs=pg_config.em_epochs,
            em_pseudocount=pg_config.em_pseudocount,
            early_stopping=pg_config.early_stopping,
            early_stop_patience=pg_config.early_stop_patience,
            min_cid_size=pg_config.min_cid_size,
            use_feature_hclt=pg_config.use_feature_hclt,
            use_restricted_vocab=pg_config.use_restricted_vocab,
            min_vocab_support=pg_config.min_vocab_support,
            min_vocab_pos_count=pg_config.min_vocab_pos_count,
            use_direct_tokens=pg_config.use_direct_tokens,
            adaptive_k=pg_config.adaptive_k,
            min_pts_per_centroid=pg_config.min_pts_per_centroid,
            head_phi=pg_config.head_phi,
            phi_min_head_n=pg_config.phi_min_head_n,
            post_estep=pg_config.post_estep,
            post_iters=pg_config.post_iters,
            tokem_epochs=pg_config.tokem_epochs
        )

        # One bad cid must not kill the whole shard: log the failure and move
        # on. A CUDA failure poisons the device context for the rest of the
        # process (every later CUDA call fails), so stop this shard here and
        # let a fresh process/retry handle the remaining cids; other errors
        # just skip the single cid.
        local trn_bpd, val_bpd
        try
            trn_bpd, val_bpd = progressive_growing(
                dataset_label=dataset,
                token_cids=Split{AbstractArray{Int32, 2}}(token_cids_trn, token_cids_val),
                raw_data=Split{AbstractArray{Int32, 2}}(trn_data[trn_filter, :], val_data[val_filter, :]),
                sentence_features=Split{AbstractArray{Float32, 2}}(trn_features_subset, val_features_subset),
                token_features=(tok_feat_subsets === nothing ? nothing : Split{AbstractArray{Float32, 3}}(tok_feat_subsets[1], tok_feat_subsets[2])),
                global_task_id=cid,
                task_identifier=task_identifier,
                config=cid_config,
                data_tag=data_tag
            )
        catch e
            errmsg = sprint(showerror, e)
            is_cuda = occursin("CUDA", errmsg) || occursin("CuError", string(typeof(e)))
            @error "progressive growing failed for cid $(cid)" exception=(e, catch_backtrace())
            open(ll_file_name, "a") do io
                write(io, @sprintf("cid: %d FAILED %s\n", cid, errmsg))
            end
            if is_cuda
                println(">>> FAILED cid #$(cid) ($(typeof(e))); CUDA context poisoned, stopping shard <<<")
                break
            end
            println(">>> FAILED cid #$(cid) ($(typeof(e))); continuing <<<")
            continue
        end
        total_trn_bpd += trn_bpd
        mean_trn_bpd = total_trn_bpd / (cid - start_cid + 1)
        if !isnan(val_bpd)
            total_val_bpd += val_bpd
            val_bpd_count += 1
        end
        mean_val_bpd = val_bpd_count > 0 ? total_val_bpd / val_bpd_count : NaN


        print(@sprintf("cid: %d trn: %.4f; val: %.4f mean(%.4f,%.4f) \n", cid, trn_bpd, val_bpd, mean_trn_bpd, mean_val_bpd))
        open(ll_file_name, "a") do io
            write(io, @sprintf("cid: %d trn: %.4f %d; val: %.4f %d mean(%.4f,%.4f)\n", cid, trn_bpd, trn_weight, val_bpd, val_weight, mean_trn_bpd, mean_val_bpd))
        end
    end
end

function mask_pads_to_missing(data::AbstractArray{<:Integer,2}, pad_id::Integer, vocab_size::Integer)
    # Raw token ids contain pad_token_id (== vocab_size, i.e. outside the
    # [0, vocab_size) range of the emission leaves). The GPU likelihood kernel
    # yields NaN for out-of-range values, so map pads (and any other
    # out-of-range ids, mirroring fit_token_emissions' skip) to `missing`,
    # which the kernel evaluates as log-prob 0 (position contributes nothing).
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

function fit_token_emissions(trn_data, trn_token_cids; num_token_clusters::Int,
        vocab_size::Int=151936, alpha::Real=1.0,
        backoff::Union{Nothing,AbstractVector}=nothing,
        pad_id::Union{Nothing,Integer}=nothing)
    @assert alpha >= 0.0 "emission smoothing alpha must be >= 0, got $(alpha)"
    positions::Int = size(trn_data, 2)
    @assert size(trn_token_cids, 2) == positions "raw training data should have the same amount of max token count in a sentence as token cluster training data"
    @assert size(trn_token_cids, 1) == size(trn_data, 1) "raw training data should have the same amount of examples as token cluster training data"

    # OPTIONAL BACKOFF DISTRIBUTION for smoothing; if not provided, compute from training data
    backoff_vec::Vector{Float32} = if backoff !== nothing
        @assert length(backoff) == vocab_size "backoff length $(length(backoff)) != vocab_size $(vocab_size)"
        b = Float32.(backoff)
        sb = sum(b)
        sb > 0 ? b ./ sb : fill(Float32(1 / vocab_size), vocab_size)
    else
        glob = zeros(Float64, vocab_size) # global token counts across all positions and clusters
        total = 0.0
        # iterate through training data and count occurrences of each token
        @inbounds for i in 1:size(trn_data, 1), pos in 1:positions
            tok = Int(trn_data[i, pos])
            (pad_id !== nothing && tok == pad_id) && continue
            idx = tok + 1 # teacher ids are 0-based -> Julia 1-based
            (1 <= idx <= vocab_size) || continue
            glob[idx] += 1.0
            total += 1.0
        end
        total > 0 ? Float32.(glob ./ total) : fill(Float32(1 / vocab_size), vocab_size)
    end

    # KMeans ids are 1-based (pred_kmeans_clusters adds +1); tolerate 0-based inputs.
    cid_zero_based::Bool = minimum(trn_token_cids) == 0

    # count occurrences of each token in each cluster at each position -> categorial distributions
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
                # Floor (backoff is sparse, so exact zeros persist); see below.
                @inbounds for v in 1:vocab_size
                    out[v] = max(out[v], 1.0f-9)
                end
                out ./= sum(out)
            elseif alpha32 == 0.0f0
                # Pure MLE; floor zeros so later log() stays finite.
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
                # Floor so tokens unseen anywhere in training still get finite
                # log-probs; otherwise validation sentences containing them get
                # -Inf likelihoods (mirrors the 1e-9 floor of the alpha == 0 branch).
                @inbounds for v in 1:vocab_size
                    out[v] = max(out[v], 1.0f-9)
                end
                out ./= sum(out)
            end
        end
    end
    token_emissions
end


# ---------------------------------------------------------------------------
# Restricted per-position vocabularies (behind PG_RESTRICT_VOCAB).
# Legacy behavior (flag off) uses fit_token_emissions above, untouched.
#
# Motivation: token emission leaves are Categorical over the full vocab
# (50k-150k) while a single (sentence-cid, position) only ever sees a small
# subset -> sparse, wasteful distributions. With restriction, each position
# keeps support = unique train tokens at that position (within this cid
# task) plus one OOV bin carrying the backoff mass of all unseen tokens, so
# test likelihoods stay finite. Unseen test tokens share one bin (slightly
# optimistic); the test OOV rate is logged alongside the eval.
# Fallback: positions with fewer train tokens than min_pos_count or a
# smaller support than min_support keep the full vocab.
# ---------------------------------------------------------------------------

struct PosVocabMap
    support::Vector{Int}              # sorted global 0-based token ids
    global_to_local::Vector{Int32}   # length vocab_size; local 0-based id, -1 = unseen
    local_size::Int                  # |support| + 1 (last bin = OOV)
end

function build_pos_vocab_maps(trn_data, positions::Int, vocab_size::Int, pad_id;
        min_support::Int=8, min_pos_count::Int=20)
    maps = Vector{Union{Nothing,PosVocabMap}}(undef, positions)
    for pos in 1:positions
        seen = Set{Int}()
        n = 0
        @inbounds for i in 1:size(trn_data, 1)
            tok = Int(trn_data[i, pos])
            (tok == pad_id || tok < 0 || tok >= vocab_size) && continue
            n += 1
            push!(seen, tok)
        end
        support = sort!(collect(seen))
        if n < min_pos_count || length(support) < min_support || length(support) >= vocab_size
            maps[pos] = nothing  # fallback: full vocab at this position
        else
            g2l = fill(Int32(-1), vocab_size)
            for (li, tok) in enumerate(support)
                g2l[tok + 1] = Int32(li - 1)  # 0-based local ids
            end
            maps[pos] = PosVocabMap(support, g2l, length(support) + 1)
        end
    end
    maps
end

function fit_token_emissions_restricted(trn_data, trn_token_cids; num_token_clusters::Int,
        vocab_size::Int=151936, alpha::Real=1.0,
        backoff::Union{Nothing,AbstractVector}=nothing,
        pad_id::Union{Nothing,Integer}=nothing,
        min_support::Int=8, min_pos_count::Int=20)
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

    cid_zero_based::Bool = minimum(trn_token_cids) == 0
    maps = build_pos_vocab_maps(trn_data, positions, vocab_size, pad_id;
        min_support=min_support, min_pos_count=min_pos_count)

    # Per-position mass of unseen tokens under the backoff (for the honest
    # OOV correction at eval: unseen test tokens share one OOV bin in the
    # circuit, true p(tok) = p_oov * backoff(tok)/unseen_sum).
    oov_unseen = fill(Float32(NaN), positions)

    per_pos = Vector{Matrix{Float32}}(undef, positions)
    alpha32 = Float32(alpha)
    for pos in 1:positions
        m = maps[pos]
        if m === nothing
            # fallback: legacy dense computation for this position
            emis = Matrix{Float32}(undef, num_token_clusters, vocab_size)
            counts = zeros(Float32, vocab_size)
            for cid in 1:num_token_clusters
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
                if n == 0
                    emis[cid, :] .= max.(backoff_vec, 1.0f-9)
                    emis[cid, :] ./= sum(emis[cid, :])
                else
                    denom = Float32(n) + alpha32
                    @inbounds for v in 1:vocab_size
                        emis[cid, v] = max((counts[v] + alpha32 * backoff_vec[v]) / denom, 1.0f-9)
                    end
                    emis[cid, :] ./= sum(emis[cid, :])
                end
            end
            per_pos[pos] = emis
        else
            K = m.local_size  # |support| + OOV bin (last)
            prior = Vector{Float32}(undef, K)
            s = 0.0f0
            for (li, tok) in enumerate(m.support)
                prior[li] = backoff_vec[tok + 1]
                s += backoff_vec[tok + 1]
            end
            prior[K] = max(1.0f0 - s, 0.0f0)  # unseen mass -> OOV bin
            if maps[pos] !== nothing
                oov_unseen[pos] = prior[K]
            end
            emis = Matrix{Float32}(undef, num_token_clusters, K)
            counts = zeros(Float32, K)
            for cid in 1:num_token_clusters
                fill!(counts, 0.0f0)
                n = 0
                @inbounds for i in 1:size(trn_data, 1)
                    c = Int(trn_token_cids[i, pos]) + (cid_zero_based ? 1 : 0)
                    c == cid || continue
                    tok = Int(trn_data[i, pos])
                    (pad_id !== nothing && tok == pad_id) && continue
                    (tok < 0 || tok >= vocab_size) && continue
                    li = m.global_to_local[tok + 1]
                    counts[li < 0 ? K : li + 1] += 1.0f0
                    n += 1
                end
                if n == 0
                    emis[cid, :] .= max.(prior, 1.0f-9)
                    emis[cid, :] ./= sum(emis[cid, :])
                else
                    denom = Float32(n) + alpha32
                    @inbounds for v in 1:K
                        emis[cid, v] = max((counts[v] + alpha32 * prior[v]) / denom, 1.0f-9)
                    end
                    emis[cid, :] ./= sum(emis[cid, :])
                end
            end
            per_pos[pos] = emis
        end
    end
    per_pos, maps, backoff_vec, oov_unseen
end

function compile_token_view_restricted(per_pos_emis::Vector{Matrix{Float32}}, pcs, positions::Int)
    map(pcs) do pc
        by_var = Dict{Int,Vector}()
        foreach(pc) do n
            isinput(n) && push!(get!(by_var, randvar(n), []), n)
        end
        views = Vector{Matrix{Float32}}(undef, positions)
        for pos in 1:positions
            leaves = get(by_var, pos, [])
            h_pos = length(leaves)
            K = size(per_pos_emis[pos], 2)
            if h_pos == 0
                views[pos] = fill(Float32(1 / K), 1, K)  # never read (no leaves)
                continue
            end
            cluster_emissions = hcat([exp.(dist(l).logps) for l in leaves]...)
            views[pos] = Matrix(cluster_emissions' * per_pos_emis[pos])
        end
        views
    end
end

function get_token_pcs_restricted(pcs, positions::Int, token_views)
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
            @assert length(get(leaf_nodes, pos, [])) <= size(token_views[hi][pos], 1) "restricted token view has fewer head states than pc leaves at pos $(pos)"
            for (h, leaf) in enumerate(get(leaf_nodes, pos, []))
                leaf.dist = Categorical(Vector{Float32}(log.(token_views[hi][pos][h, :])))
            end
        end
        token_pc
    end
end

function remap_to_local_ids(data::AbstractArray{<:Integer,2}, maps, pad_id::Integer, vocab_size::Integer)
    # Map global token ids to restricted local ids (OOV bin = last); pads and
    # out-of-range ids become `missing` (contribute nothing to likelihood).
    # Returns (remapped, oov_count, total_real).
    positions = size(data, 2)
    out = Array{Union{Missing,Int32}}(undef, size(data))
    oov = 0
    total = 0
    @inbounds for i in 1:size(data, 1), pos in 1:positions
        v = Int(data[i, pos])
        if v == pad_id || v < 0 || v >= vocab_size
            out[i, pos] = missing
            continue
        end
        m = maps[pos]
        if m === nothing
            out[i, pos] = Int32(v)
        else
            l = m.global_to_local[v + 1]
            if l < 0
                out[i, pos] = Int32(m.local_size - 1)
                oov += 1
            else
                out[i, pos] = Int32(l)
            end
        end
        total += 1
    end
    out, oov, total
end

function oov_honest_correction(val_data::AbstractArray{<:Integer,2}, maps, backoff_vec::AbstractVector, oov_unseen::AbstractVector, pad_id::Integer, vocab_size::Integer)
    # Honest OOV correction in nats (<= 0): the circuit scores every unseen
    # test token with the shared OOV bin (log p_oov), while the true
    # backoff-distributed score is log p_oov + log(backoff(tok)) - log(unseen).
    # Returns (correction_nats, oov_count). Add -correction/log(2)/Ntokens to
    # the reported (shared-bin) bpd for the honest number.
    corr = 0.0
    oov = 0
    positions = size(val_data, 2)
    @inbounds for i in 1:size(val_data, 1), pos in 1:positions
        v = Int(val_data[i, pos])
        (v == pad_id || v < 0 || v >= vocab_size) && continue
        m = maps[pos]
        (m === nothing) && continue
        if m.global_to_local[v + 1] < 0
            b = Float64(backoff_vec[v + 1])
            u = Float64(oov_unseen[pos])
            if b > 0 && u > 0 && isfinite(b) && isfinite(u)
                corr += log(b) - log(u)
            end
            oov += 1
        end
    end
    corr, oov
end


function compile_token_view(token_emissions::AbstractArray{Float32, 3}, pcs)
    positions, token_clusters, vocab_size = size(token_emissions)
    map(pcs) do pc
        by_var = Dict{Int,Vector}()
        foreach(pc) do n
            isinput(n) && push!(get!(by_var, randvar(n), []), n)
        end
        hclt_states_counts = [length(get(by_var, pos, [])) for pos in 1:positions]
        # Pruning removes different numbers of leaves per position, so H can
        # vary across positions (and a position can lose all leaves). Pad each
        # position's view to the max H with a uniform distribution; padded rows
        # are never read downstream (get_token_pcs only indexes true leaves).
        hclt_states_count = maximum(hclt_states_counts)
        @assert hclt_states_count >= 1 "head has no leaves left at any position"
        view = fill(Float32(1 / vocab_size), hclt_states_count, positions, vocab_size)
        for pos in 1:positions
            h_pos = hclt_states_counts[pos]
            h_pos == 0 && continue
            cluster_emissions = hcat([exp.(dist(l).logps) for l in by_var[pos]]...)
            view[1:h_pos, pos, :] .= cluster_emissions' * token_emissions[pos, :, :] # add across all token clusters to get the probability distribution for individual tokens
        end
        view
    end
end

function get_token_pcs(pcs, positions::Int, token_views)
    map(enumerate(pcs)) do (hi, pc)
        # Faithful copy of the head: VariationalJuice's deepcopy duplicates
        # shared subcircuits (no memoization), which inflates leaf counts.
        # Leaves get fresh distributions (replaced below), inner params are
        # carried over.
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
            # token_views rows are padded to the max H over positions; only the
            # true leaves are mapped.
            @assert length(get(leaf_nodes, pos, [])) <= size(token_views[hi], 1) "somhow the pc's leaf node distribution has a different amount of latent variables than the token view"
            for (h, leaf) in enumerate(get(leaf_nodes, pos, []))
                leaf.dist = Categorical(Vector{Float32}(log.(token_views[hi][h, pos, :])))
            end
        end
        token_pc
    end
end

# ---------------------------------------------------------------------------
# dynphi / postestep arms (dense emission path only).
#
# Legacy path fits one shared phi per (cid,pos) on hard KMeans counts and
# swaps it into every head. Below: per-head phis on head-assigned rows
# (dynphi), optionally refit with soft head responsibilities from token LLs
# (postestep E-step), plus optional token-space EM finetune of the swapped
# PCs. One [P,K,V] phi lives at a time (sequential per-head loop) to bound
# the ~6GB (K200) / ~24GB (K800) peak. Intermediate diagnostics go to stdout
# only; the final tokens/<cid>.log write below stays the single collated
# eval, so collate_ablation.py is unaffected.
# ---------------------------------------------------------------------------

function compile_single_head_view(phi_pos_k_v::AbstractArray{Float32,3}, pc)
    # Single-head version of compile_token_view (phi rows are [P,K,V]).
    positions, _, vocab_size = size(phi_pos_k_v)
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
        view[1:h_pos, pos, :] .= cluster_emissions' * phi_pos_k_v[pos, :, :]
    end
    view
end

function head_row_subsets(trn_cls_ids, num_heads::Int)
    # Same head indexing as evaluate_pcs (rows with label == h).
    map(h -> findall(trn_cls_ids .== h), 1:num_heads)
end

function global_backoff_vec(raw_trn, vocab_size::Int, pad_id)
    glob = zeros(Float64, vocab_size)
    total = 0.0
    positions = size(raw_trn, 2)
    @inbounds for i in 1:size(raw_trn, 1), pos in 1:positions
        tok = Int(raw_trn[i, pos])
        (tok == pad_id) && continue
        idx = tok + 1
        (1 <= idx <= vocab_size) || continue
        glob[idx] += 1.0
        total += 1.0
    end
    total > 0 ? Float32.(glob ./ total) : fill(Float32(1 / vocab_size), vocab_size)
end

function fit_token_emissions_soft(raw_trn, cids_1based, resp::AbstractVector;
        num_token_clusters::Int, vocab_size::Int, alpha::Real,
        backoff::AbstractVector, pad_id)
    # Soft E-step M-update: resp[n] = P(this head | sentence n); cids are
    # 1-based hard token-cluster ids (positions of the sum, not the weight).
    positions = size(raw_trn, 2)
    @assert size(cids_1based) == size(raw_trn)
    @assert length(resp) == size(raw_trn, 1)
    phi = Array{Float32,3}(undef, positions, num_token_clusters, vocab_size)
    counts = Vector{Float64}(undef, vocab_size)
    alpha_f = Float64(alpha)
    for pos in 1:positions
        for k in 1:num_token_clusters
            fill!(counts, 0.0)
            n = 0.0
            @inbounds for i in 1:size(raw_trn, 1)
                cids_1based[i, pos] == k || continue
                tok = Int(raw_trn[i, pos])
                (tok == pad_id || tok < 0 || tok >= vocab_size) && continue
                w = Float64(resp[i])
                counts[tok + 1] += w
                n += w
            end
            out = @view phi[pos, k, :]
            denom = n + alpha_f
            @inbounds for v in 1:vocab_size
                out[v] = Float32(max((counts[v] + alpha_f * Float64(backoff[v])) / denom, 1.0e-9))
            end
            out ./= sum(out)
        end
    end
    phi
end

function softmax_rows(lls::AbstractMatrix, log_prior::AbstractVector)
    # resp[n,h] propto exp(ll[n,h] + log_prior[h]); Float64 for stability.
    N, H = size(lls)
    resp = Array{Float32}(undef, N, H)
    @inbounds for n in 1:N
        m = -Inf
        for h in 1:H
            v = Float64(lls[n, h]) + Float64(log_prior[h])
            v > m && (m = v)
        end
        s = 0.0
        for h in 1:H
            r = exp(Float64(lls[n, h]) + Float64(log_prior[h]) - m)
            resp[n, h] = Float32(r)
            s += r
        end
        s > 0 || (s = 1.0)
        for h in 1:H
            resp[n, h] /= Float32(s)
        end
    end
    resp
end

function build_head_token_pcs(pcs, raw_trn, trn_cids_0based, trn_cls_ids;
        num_token_clusters::Int, vocab_size::Int, alpha::Real, pad_id,
        min_head_n::Int=50, post_iters::Int=0, tokem_epochs::Int=0,
        data_trn_gpu=nothing, em_batch_size::Int=256,
        em_pseudocount::Float64=0.1)
    H = length(pcs)
    positions = size(raw_trn, 2)
    N = size(raw_trn, 1)
    subsets = head_row_subsets(trn_cls_ids, H)
    backoff = global_backoff_vec(raw_trn, vocab_size, pad_id)
    cids_1b = Int32.(trn_cids_0based) .+ Int32(1) # fit_* treat min>=1 as 1-based
    println("  - head_phi: fitting shared phi (small-head fallback) ...")
    shared_phi = fit_token_emissions(raw_trn, cids_1b;
        num_token_clusters=num_token_clusters, vocab_size=vocab_size,
        alpha=alpha, backoff=backoff, pad_id=pad_id)
    views = Vector{Any}(undef, H)
    for h in 1:H
        rows = subsets[h]
        if length(rows) < min_head_n
            println(@sprintf("  - head %d: %d rows (< %d); shared-phi fallback", h, length(rows), min_head_n))
            views[h] = compile_single_head_view(shared_phi, pcs[h])
        else
            t = @elapsed phi_h = fit_token_emissions(raw_trn[rows, :], cids_1b[rows, :];
                num_token_clusters=num_token_clusters, vocab_size=vocab_size,
                alpha=alpha, backoff=backoff, pad_id=pad_id)
            println(@sprintf("  - head %d: phi from %d rows (%.1fs)", h, length(rows), t))
            views[h] = compile_single_head_view(phi_h, pcs[h])
            phi_h = nothing
            GC.gc()
        end
    end
    shared_phi = nothing
    GC.gc()
    token_pcs = get_token_pcs(pcs, positions, views)
    views = nothing
    GC.gc()
    if post_iters > 0
        @assert data_trn_gpu !== nothing "post_estep needs GPU train data"
        hard_w = Float64[length(s) for s in subsets]
        log_prior = log.((hard_w .+ 1.0) ./ (sum(hard_w) + H))
        for it in 1:post_iters
            mhb = CuMultiHeadBitsProbCircuit(token_pcs)
            lls = Array(loglikelihoods(mhb, data_trn_gpu, nothing; batch_size=em_batch_size))
            mhb = nothing
            GC.gc()
            best = maximum(lls; dims=2)
            println(@sprintf("  - post E-step %d/%d: mean best-head train LL %.2f", it, post_iters, sum(best) / length(best)))
            resp = softmax_rows(Float32.(lls), Float32.(log_prior))
            lls = nothing
            GC.gc()
            views_it = Vector{Any}(undef, H)
            for h in 1:H
                t = @elapsed phi_h = fit_token_emissions_soft(raw_trn, cids_1b, resp[:, h];
                    num_token_clusters=num_token_clusters, vocab_size=vocab_size,
                    alpha=alpha, backoff=backoff, pad_id=pad_id)
                println(@sprintf("    - head %d soft refit (ess %.0f, %.1fs)", h, sum(resp[:, h]), t))
                views_it[h] = compile_single_head_view(phi_h, pcs[h])
                phi_h = nothing
                GC.gc()
            end
            resp = nothing
            GC.gc()
            token_pcs = get_token_pcs(pcs, positions, views_it)
            views_it = nothing
            GC.gc()
        end
    end
    if tokem_epochs > 0
        # Token-space EM finetune of the swapped PCs on raw tokens (hard head
        # mask, mirrors cluster training). Missing-value support in the EM
        # kernel is uncertain: never fail the cid on this (keep refit PCs).
        try
            mhb_ft = CuMultiHeadBitsProbCircuit(token_pcs)
            mask = zeros(Float32, N, H)
            for (i, j) in zip(1:N, trn_cls_ids)
                (1 <= j <= H) && (mask[i, j] = 1.0f0)
            end
            println("  - token-EM finetune: $(tokem_epochs) epochs ...")
            t = @elapsed mini_batch_em_for_multihead_pc(mhb_ft, data_trn_gpu, cu(mask), tokem_epochs;
                batch_size=em_batch_size, pseudocount=em_pseudocount,
                soft_reg=0.0, soft_reg_width=3, param_inertia=parse(Float64,get(ENV,"PG_INERTIA_START","0.9")), param_inertia_end=parse(Float64,get(ENV,"PG_INERTIA_END","0.99")))
            update_parameters(mhb_ft)
            println(@sprintf("  - token-EM finetune done (%.1fs)", t))
        catch e
            rethrow(e)
        end
    end
    token_pcs
end

function evaluate_pcs(mhbpc, data_gpu::Split, effective_batch_size::Split{Int}, cls_ids::Split{Vector{Int64}}, num_vars, num_clusters, val_examples; trn_lens=nothing, val_lens=nothing)
    # trn_lens/val_lens optionally hold per-example counts of real (non-pad)
    # tokens. When given, bpd is normalized per real token with clusters
    # weighted by token counts (needed for the token-level eval where pads are
    # `missing` and sentences have variable lengths). When omitted, the
    # original uniform-length behavior is used (cluster-level eval).
    per_sample_lls = Array(loglikelihoods(mhbpc, data_gpu.trn, nothing; batch_size=effective_batch_size.trn))
    if trn_lens === nothing
        mean_trn_bpd = -mean(per_sample_lls) / log(2.0) / num_vars
    else
        @assert length(trn_lens) == size(per_sample_lls, 1) "per-example token counts must match number of training examples"
        total_trn_tokens = sum(trn_lens)
        num_trn_heads = size(per_sample_lls, 2)
        mean_trn_bpd = total_trn_tokens > 0 ? -sum(per_sample_lls) / log(2.0) / num_trn_heads / total_trn_tokens : NaN
    end
    best_lls, _ = findmax(per_sample_lls; dims=2)
    min_trn_bpd = -mean(best_lls) / log(2.0) / num_vars

    per_cluster_weight = map(1:num_clusters) do idx
        size(per_sample_lls[cls_ids.trn.==idx, idx], 1)
    end
    per_cluster_ll = map(1:num_clusters) do idx
        per_cluster_weight[idx] == 0 ? zero(Float32) : mean(per_sample_lls[cls_ids.trn.==idx, idx])
    end
    if trn_lens === nothing
        per_cluster_bpd = -per_cluster_ll / log(2.0) / num_vars
        trn_bpd = sum(per_cluster_bpd .* per_cluster_weight) / sum(per_cluster_weight)
    else
        per_cluster_tokens = map(1:num_clusters) do idx
            sum(trn_lens[cls_ids.trn .== idx])
        end
        per_cluster_ll_sum = map(1:num_clusters) do idx
            per_cluster_tokens[idx] == 0 ? zero(Float32) : sum(per_sample_lls[cls_ids.trn.==idx, idx])
        end
        per_cluster_bpd = map(1:num_clusters) do idx
            per_cluster_tokens[idx] == 0 ? zero(Float32) : -per_cluster_ll_sum[idx] / log(2.0) / per_cluster_tokens[idx]
        end
        total_trn_tokens = sum(trn_lens)
        trn_bpd = total_trn_tokens > 0 ? sum(per_cluster_bpd .* per_cluster_tokens) / total_trn_tokens : NaN
    end
    trn_perplexity = exp(trn_bpd * log(2.0))

    if val_examples > 0
        per_sample_lls_val = Array(loglikelihoods(mhbpc, data_gpu.val, nothing; batch_size=effective_batch_size.val))
        if val_lens === nothing
            mean_val_bpd = -mean(per_sample_lls_val) / log(2.0) / num_vars
        else
            @assert length(val_lens) == size(per_sample_lls_val, 1) "per-example token counts must match number of validation examples"
            total_val_tokens = sum(val_lens)
            num_val_heads = size(per_sample_lls_val, 2)
            mean_val_bpd = total_val_tokens > 0 ? -sum(per_sample_lls_val) / log(2.0) / num_val_heads / total_val_tokens : NaN
        end
        best_lls_val, _ = findmax(per_sample_lls_val; dims=2)
        min_val_bpd = -mean(best_lls_val) / log(2.0) / num_vars


        per_cluster_weight_val = map(1:num_clusters) do idx
            sum(cls_ids.val .== idx)
        end

        per_cluster_ll_val = map(1:num_clusters) do idx
            if per_cluster_weight_val[idx] > 0
                mean(per_sample_lls_val[cls_ids.val.==idx, idx])
            else
                zero(Float32)
            end
        end

        if val_lens === nothing
            per_cluster_bpd_val = -per_cluster_ll_val / log(2.0) / num_vars
            val_bpd = sum(per_cluster_bpd_val .* per_cluster_weight_val) / sum(per_cluster_weight_val)
        else
            per_cluster_tokens_val = map(1:num_clusters) do idx
                sum(val_lens[cls_ids.val .== idx])
            end
            per_cluster_ll_sum_val = map(1:num_clusters) do idx
                per_cluster_tokens_val[idx] == 0 ? zero(Float32) : sum(per_sample_lls_val[cls_ids.val.==idx, idx])
            end
            per_cluster_bpd_val = map(1:num_clusters) do idx
                per_cluster_tokens_val[idx] == 0 ? zero(Float32) : -per_cluster_ll_sum_val[idx] / log(2.0) / per_cluster_tokens_val[idx]
            end
            total_val_tokens = sum(val_lens)
            val_bpd = total_val_tokens > 0 ? sum(per_cluster_bpd_val .* per_cluster_tokens_val) / total_val_tokens : NaN
        end
        val_perplexity = exp(val_bpd * log(2.0))
    else
        mean_val_bpd = NaN
        val_bpd = NaN
        val_perplexity = NaN
    end
    # EvaluationResult stores Float32 Splits, but the bpd arithmetic above
    # promotes to Float64 (log(2.0) is Float64) and Split has no convert
    # method, so cast explicitly.
    EvaluationResult(
        Split{Float32}(Float32(trn_bpd), Float32(val_bpd)),
        Split{Float32}(Float32(trn_perplexity), Float32(val_perplexity)),
        Split{Float32}(Float32(mean_trn_bpd), Float32(mean_val_bpd)),
        Float32.(per_cluster_ll),
    )
end

function log_evaluation(eval::EvaluationResult, mhbpc, num_clusters::Integer, num_heads::Integer; filename::String)
    mkpath(dirname(filename))
    println("  - Weighted bpd: ($(eval.bpd.trn),$(eval.bpd.val))")
    println("  - Weighted perplexity: ($(eval.perplexity.trn),$(eval.perplexity.val))")
    println("  - Overall average bpd: ($(eval.mean_bpd.trn),$(eval.mean_bpd.val))")
    println("  - Number of nodes: $(length(mhbpc.bpc.nodes) - 1)")
    println("  - Number of edges: $(length(mhbpc.bpc.edge_layers_up.vectors) - num_clusters)")

    open(filename, "a") do io
        write(io, @sprintf("trn: %.4f(%.4f) val: %.4f(%.4f) n_cls:%d \n", eval.bpd.trn, eval.perplexity.trn, eval.bpd.val, eval.perplexity.val, num_heads))
    end
end

function progressive_growing(;
    dataset_label, token_cids::Split{<:AbstractArray{<:Integer, 2}}, raw_data::Split{<:AbstractArray{<:Integer, 2}}, sentence_features::Split{<:AbstractArray{Float32, 2}},
    token_features=nothing,
    global_task_id, task_identifier, config::ProgressiveGrowingConfig,
    data_tag::String="10M"
)
    # Load tokenizer/model metadata written by the earlier Python preprocessing step.
    # NOTE: must follow the data subdir (the old top-level file belongs to a
    # different annotation and only matched 10M by luck: same vocab/pad).
    metadata_path = joinpath(ENV["BASE_PATH"], "exps", "LVD_for_wikitext", "data", "data_$(dataset_label)", data_tag, "model_metadata.json")
    @assert isfile(metadata_path) "missing model metadata file: $(metadata_path)"
    metadata_file = pyimport("builtins").open(metadata_path, "r", encoding="utf-8")
    metadata = pyimport("json").load(metadata_file)
    metadata_file.close()

    pad_token_id = Int(metadata["pad_token_id"])
    vocab_size = Int(metadata["vocab_size"])

    @assert size(token_cids.trn, 2) == size(raw_data.trn, 2) "token cluster assignments and raw token data do not have the same number of positions (max sentence size)"

    num_examples = Split{Int}(size(token_cids.trn, 1), size(token_cids.val, 1))
    num_token_positions::Int = size(token_cids.trn, 2)

    # KMeans ids are 1-based; Categorical leaves, Chow-Liu MI, and GPU kernels are 0-based.
    trn_token_cids = Int32.(token_cids.trn) .- Int32(1)
    val_token_cids = Int32.(token_cids.val) .- Int32(1)
    if !config.use_direct_tokens
        if !isempty(trn_token_cids)
            @assert minimum(trn_token_cids) >= 0 && maximum(trn_token_cids) < config.num_token_clusters "token cluster ids outside 0:$(config.num_token_clusters - 1)"
        end
        if !isempty(val_token_cids)
            @assert minimum(val_token_cids) >= 0 && maximum(val_token_cids) < config.num_token_clusters "val token cluster ids outside 0:$(config.num_token_clusters - 1)"
        end
    end

    # Some global positionwise clusters can be extremely small. FAISS KMeans
    # requires n_examples >= n_clusters, so cap local cluster counts per task.
    num_init_clusters = max(1, min(config.num_init_clusters, num_examples.trn))
    num_final_clusters = max(1, min(config.num_final_clusters, num_examples.trn))

    effective_batch_size = Split(min(config.batch_size, num_examples.trn), min(128, max(num_examples.val, 1)))

    token_cids_gpu = Split(cu(trn_token_cids), cu(val_token_cids))

    # Direct-token mode trains the HCLT on actual (0-based global) token ids
    # instead of token cluster ids. Everything downstream uses obs_gpu and
    # obs_cats uniformly; in cluster mode these alias the cluster id data.
    if config.use_direct_tokens
        @assert pad_token_id < vocab_size "direct-token mode needs pad id inside vocab (got pad $(pad_token_id), vocab $(vocab_size)); pads are a training category and masked (missing) at eval"
    end
    obs_cats = config.use_direct_tokens ? vocab_size : config.num_token_clusters
    obs_gpu = config.use_direct_tokens ?
        Split(cu(Int32.(raw_data.trn)), cu(Int32.(raw_data.val))) : token_cids_gpu

    if !isdir("temp/temp_$(dataset_label)/init_pcs/$(task_identifier)")
        mkpath("temp/temp_$(dataset_label)/init_pcs/$(task_identifier)")
    end

    if !isdir("temp/temp_$(dataset_label)/final_pcs/$(task_identifier)")
        mkpath("temp/temp_$(dataset_label)/final_pcs/$(task_identifier)")
    end


    if !isdir("temp/temp_$(dataset_label)/logs/$(task_identifier)")
        mkpath("temp/temp_$(dataset_label)/logs/$(task_identifier)")
    end

    grow_ll_file_name = "temp/temp_$(dataset_label)/logs/$(task_identifier)/$(global_task_id).log"

    # Perform initial KMeans clustering (use capped counts: FAISS needs n >= k)
    # print("> Clustering all samples into $(num_init_clusters) clusters... ")
    t = @elapsed begin
        centroids = py"train_kmeans_model"(sentence_features.trn, num_init_clusters)
        trn_cls_ids = Int64.(py"pred_kmeans_clusters"(centroids, sentence_features.trn))
        val_cls_ids = Int64.(py"pred_kmeans_clusters"(centroids, sentence_features.val))
    end
    # println(@sprintf("done (%.2fs)", t))
    GC.gc()

    # Generate initial structure
    base_dir = "temp/temp_$(dataset_label)/init_pcs/$(task_identifier)/$(global_task_id)"
    if !isdir(base_dir)
        mkpath(base_dir)
    end
    base_dir1 = "temp/temp_$(dataset_label)/final_pcs/$(task_identifier)/$(global_task_id)"
    if !isdir(base_dir1)
        mkpath(base_dir1)
    end
    init_pc_fname = joinpath(base_dir, "init_pc_$(num_init_clusters).jpc")
    # final_pc_fname = joinpath(base_dir1, "final_pc_$(num_final_clusters).jpc")

    function build_init_pc()
        println("> Constructing initial multi-headed PC... (feature_hclt=$(config.use_feature_hclt))")
        GC.gc()  # feature tensors from the previous round are large; free before refitting
        token_cid_datasets = []
        token_feature_datasets = []
        for cid = 1:num_init_clusters
            token_cid_dataset = config.use_direct_tokens ?
                Int32.(raw_data.trn[trn_cls_ids.==cid, :]) : trn_token_cids[trn_cls_ids.==cid, :]
            # Convert to CPU Array explicitly just in case to avoid passing mixed arrays
            push!(token_cid_datasets, Array(token_cid_dataset))
            if config.use_feature_hclt
                @assert token_features !== nothing "use_feature_hclt needs token_features"
                push!(token_feature_datasets, Array(token_features.trn[trn_cls_ids.==cid, :, :]))
            end
        end
        println("dataset: $(dataset_label)")
        fresh = if config.use_feature_hclt
            joined_hclt(token_cid_datasets, config.num_hclt_latents; token_feature_datasets=token_feature_datasets, use_feature_structure=true, num_cats=obs_cats, input_type=Categorical)
        else
            joined_hclt(token_cid_datasets, config.num_hclt_latents; num_cats=obs_cats, input_type=Categorical)
        end
        fresh = fresh[1:num_init_clusters]
        init_parameters(fresh; perturbation=parse(Float64, get(ENV,"PG_INIT_PERTURB","0.4")))

        recovery_write_mhpc(init_pc_fname, fresh)
        return fresh
    end

    if !isfile(init_pc_fname)
        pcs = build_init_pc()
    else
        println("> Loaded initial multi-headed PC")
        pcs = read_mhpc(init_pc_fname)
        # Self-heal stale init_pcs: the filename encodes only
        # num_init_clusters, not num_token_clusters, so an init built for a
        # smaller effective K (e.g. tiny-data era) would pass here but crash
        # much later in compile_token_view. Detect it now (cheap) and
        # rebuild instead of wasting a full 50-epoch EM run.
        leaf_cats_ok = true
        for pc in pcs
            foreach(pc) do n
                if isinput(n) && length(dist(n).logps) != obs_cats
                    leaf_cats_ok = false
                end
            end
        end
        if !leaf_cats_ok
            @warn "Ignoring stale $(init_pc_fname): leaf categorical size != obs_cats=$(obs_cats); rebuilding."
            rm(init_pc_fname)
            pcs = build_init_pc()
        end
    end

    ##### Main loop #####
    mean_trn_bpd = 0.0
    mean_val_bpd = 0.0
    trn_bpd = 0.0
    val_bpd = 0.0


    ##choose which ckpt to save
    if num_final_clusters == 20
        c = [5, 10, 15, 20]
    elseif num_final_clusters == 10
        c = [4, 7, 10]
    elseif num_final_clusters == 5
        c = [3, 4, 5]
    elseif num_final_clusters == 4
        c = [4]
    elseif num_final_clusters == 1
        c = [1]
    else
        # Happens for tiny global clusters after capping num_final_clusters.
        c = [num_final_clusters]
    end


    final_pc_fnames = []
    for ci in c
        final_pc_fname = joinpath(base_dir1, "final_pc_$(ci).jpc")
        push!(final_pc_fnames, final_pc_fname)
    end
    final_pc_fname = final_pc_fnames[1]

    for iter = num_init_clusters:2*num_final_clusters
        println("==== Iteration $(iter) ====")

        num_clusters = length(pcs)

        ## Step 1: train the multi-head PC
        println("> Training multi-head PC...")
        mhbpc = CuMultiHeadBitsProbCircuit(pcs)
        trn_head_mask = zeros(Float32, num_examples.trn, num_clusters)
        ids = [CartesianIndex(i, j) for (i, j) in zip(collect(1:num_examples.trn), trn_cls_ids)]
        trn_head_mask[ids] .= one(Float32)
        trn_head_mask_gpu = cu(trn_head_mask)

        lls = if !config.early_stopping
            mini_batch_em_for_multihead_pc(
                mhbpc, obs_gpu.trn, trn_head_mask_gpu, config.em_epochs;
                batch_size=effective_batch_size.trn, pseudocount=config.em_pseudocount, soft_reg=0.0, soft_reg_width=3,
                param_inertia=parse(Float64,get(ENV,"PG_INERTIA_START","0.9")), param_inertia_end=parse(Float64,get(ENV,"PG_INERTIA_END","0.99"))
            )
        else
            # Chunked EM with validation-selected best checkpoint.
            # update_parameters syncs heap params back into pcs, so a
            # write/read roundtrip is a sharing-safe snapshot (a plain
            # deepcopy would duplicate shared subcircuits and inflate leaves).
            println("  (early stopping on val bpd, patience $(config.early_stop_patience))")
            flush(stdout)
            chunk = 10
            remaining = config.em_epochs
            best_val = Inf
            best_ckpt = joinpath(base_dir1, "best_tmp_$(global_task_id).jpc")
            cur_lls = nothing
            no_improve = 0
            rm(best_ckpt; force=true)
            while remaining > 0
                e = min(chunk, remaining)
                cur_lls = mini_batch_em_for_multihead_pc(
                    mhbpc, obs_gpu.trn, trn_head_mask_gpu, e;
                    batch_size=effective_batch_size.trn, pseudocount=config.em_pseudocount, soft_reg=0.0, soft_reg_width=3,
                    param_inertia=parse(Float64,get(ENV,"PG_INERTIA_START","0.9")), param_inertia_end=parse(Float64,get(ENV,"PG_INERTIA_END","0.99"))
                )
                update_parameters(mhbpc)
                v = if num_examples.val > 0
                    per_sample_lls = Array(loglikelihoods(mhbpc, obs_gpu.val[1:2:end, :], nothing; batch_size=effective_batch_size.val))
                    -mean(per_sample_lls) / log(2.0) / num_token_positions
                else
                    NaN
                end
                remaining -= e
                if !isnan(v) && v < best_val
                    best_val = v
                    no_improve = 0
                    recovery_write_mhpc(best_ckpt, pcs)
                else
                    no_improve += 1
                end
                println("    - EM chunk done; val bpd: $(v) (best: $(best_val))")
                flush(stdout)
                if no_improve >= config.early_stop_patience
                    println("    - Early stopping: no improvement for $(no_improve) chunks.")
                    break
                end
            end
            if isfile(best_ckpt)
                pcs = read_mhpc(best_ckpt)
                mhbpc = CuMultiHeadBitsProbCircuit(pcs)
                rm(best_ckpt; force=true)
            else
                @warn "early stopping never improved; keeping last-epoch params"
            end
            cur_lls
        end
        update_parameters(mhbpc)

        mean_bpd = if num_examples.val > 0
            per_sample_lls = Array(loglikelihoods(mhbpc, obs_gpu.val, nothing; batch_size=effective_batch_size.val))
            -mean(per_sample_lls) / log(2.0) / num_token_positions
        else
            NaN
        end

        println("  - Train bpd: $(-lls[end] / log(2.0) / num_token_positions)")
        println("  - Test  bpd: $mean_bpd")
        println("  - Number of nodes: $(length(mhbpc.bpc.nodes) - 1)")
        println("  - Number of edges: $(length(mhbpc.bpc.edge_layers_up.vectors) - num_clusters)")

        ## Step 2: prune multi-head PC
        print("> Pruning multi-head PC...")
        t = @elapsed pcs = prune_pc(pcs, obs_gpu.trn, trn_head_mask_gpu; batch_size=effective_batch_size.trn, prune_threshold=config.prune_threshold, mhbpc)
        println(@sprintf("done (%.2fs)", t))

        ## Step 3: evaluate and re-assign cluster ids
        mhbpc = CuMultiHeadBitsProbCircuit(pcs)

        eval::EvaluationResult = evaluate_pcs(mhbpc, obs_gpu, effective_batch_size, Split(trn_cls_ids, val_cls_ids), num_token_positions, num_clusters, num_examples.val)

        log_evaluation(eval, mhbpc, num_clusters, length(pcs); filename=grow_ll_file_name)
        trn_bpd, val_bpd = eval.bpd.trn, eval.bpd.val

        if length(c) == 1
            if length(pcs) >= c[1] && !isfile(final_pc_fname)
                recovery_write_mhpc(final_pc_fname, pcs)
                break
            end
        else
            for i = 2:length(c)-1
                if length(pcs) >= c[i] && length(pcs) < c[i+1]
                    final_pc_fname = final_pc_fnames[i]
                    break
                end
            end

            if length(pcs) >= c[end]
                final_pc_fname = final_pc_fnames[end]
            end

            if length(pcs) >= c[1]
                if !isfile(final_pc_fname)
                    recovery_write_mhpc(final_pc_fname, pcs)
                end
            end

            if length(pcs) >= c[end]
                for final_pc_fname in final_pc_fnames
                    if !isfile(final_pc_fname)
                        recovery_write_mhpc(final_pc_fname, pcs)
                    end
                end
                break
            end
        end

        reassign_lls = Array(loglikelihoods(mhbpc, obs_gpu.trn, nothing; batch_size=effective_batch_size.trn))
        reassign_lls[ids] .+= parse(Float64,get(ENV,"PG_REASSIGN_MARGIN","1.0")) # Reluctant to switch cluster id
        _, mxcls = findmax(reassign_lls; dims=2)
        trn_cls_ids = map(id -> id.I[2], mxcls[:, 1])


        ## Step 4: decide clusters to grow
        # Recompute cluster weights after the reassignment above.  The weights
        # computed for reporting still refer to the previous assignments; using
        # them here can select clusters that became empty, which then gives a
        # zero grow batch size and crashes in grow_heads_by_flows.
        current_cluster_weight = map(1:num_clusters) do idx
            sum(trn_cls_ids .== idx)
        end
        grow_cls_true = Int[]
        sorted_lls = sortperm(eval.per_cluster_ll)
        thr = Int(round(num_examples.trn * 0.4))
        cnt = 0
        for cluster in sorted_lls
            if current_cluster_weight[cluster] == 0 || isnan(eval.per_cluster_ll[cluster])
                continue
            end
            push!(grow_cls_true, cluster)
            cnt += current_cluster_weight[cluster]
            if cnt > thr
                break
            end
        end

        if isempty(grow_cls_true)
            println("No non-empty clusters selected for growing; stopping progressive growing.")
            for final_pc_fname in final_pc_fnames
                if !isfile(final_pc_fname)
                    recovery_write_mhpc(final_pc_fname, pcs)
                end
            end
            break
        end

        if num_final_clusters <= 5
            target_n_clusters = length(grow_cls_true) + 1
        else
            thr1 = cnt ÷ 8000 #if dataset == "CIFAR10": 2500
            rand_min = length(grow_cls_true) + 1
            rand_max = min(num_final_clusters, 2 * length(grow_cls_true), thr1)
            if rand_min > rand_max
                print("\n thr1:", thr1, "\n")
                for final_pc_fname in final_pc_fnames
                    if !isfile(final_pc_fname)
                        recovery_write_mhpc(final_pc_fname, pcs)
                    end
                end
                break
            end
            target_n_clusters = rand_min + Int(round(rand() * (rand_max - rand_min)))
        end

        grow_n_clusters = target_n_clusters - length(grow_cls_true)
        grow_cls = grow_cls_true[1:grow_n_clusters]


        ## Step 5-1: grow the multi-head PC
        print("> Growing the multi-head PC...")
        t = @elapsed pcs = begin
            filter = zeros(Bool, num_examples.trn)
            for cluster in grow_cls
                filter .|= (trn_cls_ids .== cluster)
            end
            num_grow_examples = sum(filter)
            if num_grow_examples == 0
                error("Selected grow clusters $(grow_cls) contain no training examples after reassignment.")
            end
            head_mask = zeros(Float32, num_examples.trn, num_clusters)
            ids = [CartesianIndex(i, j) for (i, j) in zip(collect(1:num_examples.trn), trn_cls_ids)]
            head_mask[ids] .= one(Float32)
            grow_batch_size = min(effective_batch_size.trn, num_grow_examples)
            pcs = VariationalJuice.grow_heads_by_flows_exact(
                pcs, obs_gpu.trn[filter, :], cu(head_mask[filter, :]);
                sigma=parse(Float64,get(ENV,"PG_GROW_SIGMA","0.2")), node_selection_method="percentage",
                node_selection_args=Dict("grow_frac" => parse(Float64,get(ENV,"PG_NODE_GROW_FRAC",string(max(grow_n_clusters / (grow_n_clusters + num_clusters), 0.2))))),
                batch_size=grow_batch_size
            )
            @assert length(pcs) == num_clusters + grow_n_clusters
            pcs
        end
        println(@sprintf("done (%.2fs)", t))

        ## Step 5-2: update cluster ids
        all_trn_features = []
        old_centroids = []
        all_trn_data = []
        print("> Updating cluster ids...\n")
        for (i, cluster) in enumerate(grow_cls_true)
            trn_filter = (trn_cls_ids .== cluster)
            if i == 1
                all_trn_data = raw_data.trn[trn_filter, :]
                all_trn_features = sentence_features.trn[trn_filter, :]
                old_centroids = mean(sentence_features.trn[trn_filter, :], dims=1)
            else
                all_trn_data = cat(all_trn_data, raw_data.trn[trn_filter, :], dims=1)
                all_trn_features = cat(all_trn_features, sentence_features.trn[trn_filter, :], dims=1)
                old_centroids = cat(old_centroids, mean(sentence_features.trn[trn_filter, :], dims=1), dims=1)
            end
        end

        centroids = py"train_kmeans_model"(all_trn_features, target_n_clusters, centroids=old_centroids)
        trn_filter = zeros(Bool, num_examples.trn)
        val_filter = zeros(Bool, num_examples.val)
        for cluster in grow_cls_true
            trn_filter .|= (trn_cls_ids .== cluster)
            val_filter .|= (val_cls_ids .== cluster)
        end
        cls_ids_trn = Int64.(py"pred_kmeans_clusters"(centroids, sentence_features.trn[trn_filter, :]))
        cls_ids_val = Int64.(py"pred_kmeans_clusters"(centroids, sentence_features.val[val_filter, :]))
        GC.gc()
        for j = 1:target_n_clusters
            if j <= length(grow_cls_true)
                @views trn_cls_ids[trn_filter][cls_ids_trn.==j] .= grow_cls_true[j]
                @views val_cls_ids[val_filter][cls_ids_val.==j] .= grow_cls_true[j]
            else
                @views trn_cls_ids[trn_filter][cls_ids_trn.==j] .= j + num_clusters - length(grow_cls_true)
                @views val_cls_ids[val_filter][cls_ids_val.==j] .= j + num_clusters - length(grow_cls_true)
            end
        end
    end

    # Fit once at the end: phi depends only on (trn_data, trn_token_cids), so this is
    # identical to fitting before the loop but keeps ~8GB out of peak loop memory.
    local token_views, data_gpu, token_pcs
    if config.use_direct_tokens
        # Trained PCs already model tokens: evaluate them directly on raw
        # token ids (pads masked). No emission mapping, no OOV bins.
        println("> Direct-token mode: evaluating trained PCs on raw token ids")
        data_gpu = Split(cu(mask_pads_to_missing(raw_data.trn, pad_token_id, vocab_size)), cu(mask_pads_to_missing(raw_data.val, pad_token_id, vocab_size)))
        token_pcs = pcs
    elseif !config.use_restricted_vocab
        data_gpu = Split(cu(mask_pads_to_missing(raw_data.trn, pad_token_id, vocab_size)), cu(mask_pads_to_missing(raw_data.val, pad_token_id, vocab_size)))
        if config.head_phi || config.post_estep
            # dynphi/postestep arms: per-head emissions (+ soft refit / EM
            # finetune). Restricted-vocab path keeps shared phi (see below).
            token_pcs = build_head_token_pcs(pcs, raw_data.trn, trn_token_cids, trn_cls_ids;
                num_token_clusters=config.num_token_clusters, vocab_size=vocab_size,
                alpha=config.token_emission_alpha, pad_id=pad_token_id,
                min_head_n=config.phi_min_head_n,
                post_iters=(config.post_estep ? config.post_iters : 0),
                tokem_epochs=(config.post_estep ? config.tokem_epochs : 0),
                data_trn_gpu=data_gpu.trn, em_batch_size=effective_batch_size.trn,
                em_pseudocount=config.em_pseudocount)
        else
            token_emissions = fit_token_emissions(raw_data.trn, trn_token_cids;
                num_token_clusters=config.num_token_clusters, vocab_size=vocab_size, alpha=config.token_emission_alpha, pad_id=pad_token_id)
            token_views = compile_token_view(token_emissions, pcs)
            token_pcs = get_token_pcs(pcs, num_token_positions, token_views)
        end
    else
        if config.head_phi || config.post_estep
            println("> WARNING: head_phi/post_estep are dense-path only in v1; restricted path uses shared phi.")
        end
        (per_pos_emis, pos_maps, emis_backoff, pos_oov_unseen) = fit_token_emissions_restricted(raw_data.trn, trn_token_cids;
            num_token_clusters=config.num_token_clusters, vocab_size=vocab_size, alpha=config.token_emission_alpha, pad_id=pad_token_id,
            min_support=config.min_vocab_support, min_pos_count=config.min_vocab_pos_count)
        n_rest = count(m -> m !== nothing, pos_maps)
        ks = [m.local_size for m in pos_maps if m !== nothing]
        println("> Restricted vocab: $(n_rest)/$(num_token_positions) positions restricted"
            * (n_rest > 0 ? @sprintf(" (mean local size %.1f, min %d, max %d vs full %d)", sum(ks) / length(ks), minimum(ks), maximum(ks), vocab_size) : ""))
        token_views = compile_token_view_restricted(per_pos_emis, pcs, num_token_positions)
        (trn_local, _, _) = remap_to_local_ids(raw_data.trn, pos_maps, pad_token_id, vocab_size)
        (val_local, val_oov, val_total) = remap_to_local_ids(raw_data.val, pos_maps, pad_token_id, vocab_size)
        println(@sprintf("> Restricted vocab test OOV: %d/%d tokens (%.2f%%)", val_oov, val_total, val_total > 0 ? 100 * val_oov / val_total : 0.0))
        data_gpu = Split(cu(trn_local), cu(val_local))
        token_pcs = get_token_pcs_restricted(pcs, num_token_positions, token_views)
    end
    mhbpc_tok = CuMultiHeadBitsProbCircuit(token_pcs)

    num_tok_examples = Split(size(raw_data.trn, 1), size(raw_data.val, 1))
    trn_tok_lens = count_real_tokens(raw_data.trn, pad_token_id, vocab_size)
    val_tok_lens = count_real_tokens(raw_data.val, pad_token_id, vocab_size)

    save_tuning_evidence(token_pcs, mhbpc_tok, data_gpu, raw_data, trn_tok_lens, val_tok_lens, effective_batch_size, global_task_id)
    eval_tok = evaluate_pcs(mhbpc_tok, data_gpu, effective_batch_size, Split(trn_cls_ids, val_cls_ids), num_token_positions, length(pcs), num_tok_examples.val; trn_lens=trn_tok_lens, val_lens=val_tok_lens)

    print("> Eval on Dataset with Tokens: ")

    tok_log_fname = "temp/temp_$(dataset_label)/logs/$(task_identifier)/tokens/$(global_task_id).log"
    log_evaluation(eval_tok, mhbpc_tok, length(pcs), length(token_pcs); filename=tok_log_fname)
    if config.use_restricted_vocab && !config.use_direct_tokens
        # Honest OOV correction: distribute shared-bin mass by backoff proportions.
        corr_nats, corr_oov = oov_honest_correction(raw_data.val, pos_maps, emis_backoff, pos_oov_unseen, pad_token_id, vocab_size)
        n_val_tok = sum(val_tok_lens)
        if !isnan(eval_tok.bpd.val) && n_val_tok > 0
            corr_bpt = (-corr_nats / log(2.0)) / n_val_tok
            honest_val = eval_tok.bpd.val + corr_bpt
            println(@sprintf("> Honest token-eval (OOV backoff-distributed): val bpd %.4f (shared-bin %.4f + corr %.4f over %d OOV tokens)",
                honest_val, eval_tok.bpd.val, corr_bpt, corr_oov))
            open(tok_log_fname, "a") do io
                write(io, @sprintf("honest_tok_val_bpd: %.4f oov_corr_bpt: %.4f oov_tokens: %d\n", honest_val, corr_bpt, corr_oov))
            end
        else
            println("> Honest token-eval: skipped (no val bpd)")
        end
    end

    trn_bpd, val_bpd
end

if get(ENV, "PG_NO_MAIN", "0") != "1"
    start_cid = parse(Int, ARGS[1])
end_cid = parse(Int, ARGS[2])
num_independent_clusters = parse(Int, ARGS[3])
dataset = ARGS[4]
println("dataset: $(dataset)")

num_token_clusters = parse(Int, get(ENV, "PG_TOKEN_CLUSTERS", "200"))
num_sentence_clusters = parse(Int, get(ENV, "PG_SENT_CLUSTERS", "400"))
num_hclt_latents = parse(Int, get(ENV, "PG_HCLT_LATENTS", "16"))
num_init_clusters = parse(Int, get(ENV, "PG_INIT_CLUSTERS", "2"))
num_final_clusters = parse(Int, get(ENV, "PG_FINAL_CLUSTERS", "4"))
batch_size = parse(Int, get(ENV, "PG_BATCH_SIZE", "256"))
max_grow_frac = parse(Float64, get(ENV, "PG_GROW_FRAC", "0.4"))
prune_threshold = parse(Float32, get(ENV, "PG_PRUNE_TH", "1e-4"))
token_emission_alpha = parse(Float32, get(ENV, "PG_TOKEN_ALPHA", "1.0"))
em_epochs = parse(Int, get(ENV, "PG_EM_EPOCHS", "50"))
em_pseudocount = parse(Float64, get(ENV, "PG_EM_PSEUDOCOUNT", "0.1"))
early_stopping = get(ENV, "PG_EARLY_STOP", "0") == "1"
early_stop_patience = parse(Int, get(ENV, "PG_PATIENCE", "5"))
min_cid_size = parse(Int, get(ENV, "PG_MIN_CID", "1"))
use_feature_hclt = get(ENV, "PG_FEATURE_HCLT", "0") == "1"
use_restricted_vocab = get(ENV, "PG_RESTRICT_VOCAB", "0") == "1"
min_vocab_support = parse(Int, get(ENV, "PG_MIN_VOCAB_SUPPORT", "8"))
min_vocab_pos_count = parse(Int, get(ENV, "PG_MIN_VOCAB_COUNT", "20"))
use_direct_tokens = get(ENV, "PG_DIRECT_TOKENS", "0") == "1"
adaptive_k = get(ENV, "PG_ADAPTIVE_K", "0") == "1"
min_pts_per_centroid = parse(Int, get(ENV, "PG_MIN_PTS_PER_CENTROID", "100"))
head_phi = get(ENV, "PG_HEAD_PHI", "0") == "1"
phi_min_head_n = parse(Int, get(ENV, "PG_PHI_MIN_HEAD_N", "50"))
post_estep = get(ENV, "PG_POST_ESTEP", "0") == "1"
post_iters = parse(Int, get(ENV, "PG_POST_ITERS", "2"))
tokem_epochs = parse(Int, get(ENV, "PG_TOKEM_EPOCHS", "0"))
data_tag = get(ENV, "PG_DATA_TAG", "10M")
# Ablation mode: namespaced artifacts (task id suffix) + fixed cid list.
# Empty = production behavior (range loop, unprefixed task id).
abl_tag = get(ENV, "ABL_TAG", "")
@assert all(c -> isletter(c) || isdigit(c) || c == '_', abl_tag) "ABL_TAG must match [A-Za-z0-9_], got '$(abl_tag)'"
abl_cids = Int[]
abl_spec = ""
for s in split(get(ENV, "ABL_CIDS", ""), ","; keepempty=false)
    s = strip(s)
    if s == "auto"
        global abl_spec = "auto"
    else
        push!(abl_cids, parse(Int, s))
    end
end
if !isempty(abl_tag)
    println("ablation tag: $(abl_tag); cids: $(isempty(abl_cids) ? "range $(start_cid)-$(end_cid)" : abl_cids)")
end

main(; dataset=dataset,
    start_cid=start_cid,
    end_cid=end_cid,
    abl_cids=abl_cids,
    abl_tag=abl_tag,
    abl_spec=abl_spec,
    data_tag=data_tag,
    pg_config=ProgressiveGrowingConfig(
        num_token_clusters,
        num_sentence_clusters,
        num_hclt_latents,
        num_init_clusters,
        num_final_clusters,
        batch_size,
        max_grow_frac,
        prune_threshold,
        token_emission_alpha;
        em_epochs=em_epochs,
        em_pseudocount=em_pseudocount,
        early_stopping=early_stopping,
        early_stop_patience=early_stop_patience,
        min_cid_size=min_cid_size,
        use_feature_hclt=use_feature_hclt,
        use_restricted_vocab=use_restricted_vocab,
        min_vocab_support=min_vocab_support,
        min_vocab_pos_count=min_vocab_pos_count,
        use_direct_tokens=use_direct_tokens,
        adaptive_k=adaptive_k,
        min_pts_per_centroid=min_pts_per_centroid,
        head_phi=head_phi,
        phi_min_head_n=phi_min_head_n,
        post_estep=post_estep,
        post_iters=post_iters,
        tokem_epochs=tokem_epochs
    ))
end
