struct ProgressiveGrowingConfig
    num_token_clusters::Int
    num_sentence_clusters::Int
    num_hclt_latents::Int
    num_init_clusters::Int
    num_final_clusters::Int
    batch_size::Int
    max_grow_frac::Float64
    prune_threshold::Float32
    token_emission_alpha::Float32
    # Training dynamics (keyword-only, default = legacy behavior).
    em_epochs::Int
    em_pseudocount::Float64
    # Validation-selected best checkpoint inside each EM phase
    # (chunked EM, file-based snapshot). Off by default.
    early_stopping::Bool
    early_stop_patience::Int
    # Cids with fewer training sentences are skipped (like empty ones).
    # Default 1 = legacy behavior (only exactly-empty cids skip).
    min_cid_size::Int
    # HCLT structure learning from token embedding cosine similarities
    # instead of categorical Chow-Liu MI. Off by default = legacy behavior.
    use_feature_hclt::Bool
    # Restricted per-position vocabularies for token emission leaves:
    # each position keeps only tokens seen in training (+1 OOV bin) instead
    # of the full vocab. Off by default = legacy behavior.
    use_restricted_vocab::Bool
    # Fallback thresholds: positions with fewer train tokens than
    # min_vocab_pos_count or a smaller support than min_vocab_support keep
    # the full vocab.
    min_vocab_support::Int
    min_vocab_pos_count::Int
    # Train the HCLT on actual token ids instead of token cluster ids
    # (no emission mapping; token eval is direct). Off by default.
    use_direct_tokens::Bool
    # dynK arm: adaptive per-(cid,pos) token clusters, capped by real-token
    # counts (late positions are pad-heavy) enforcing min_pts_per_centroid.
    # Off by default = legacy single cap min(K, trn_weight).
    adaptive_k::Bool
    min_pts_per_centroid::Int
    # dynphi arm: head-specific token emissions (one [P,K,V] phi per final
    # head fitted on that head's rows; heads below phi_min_head_n fall back
    # to the shared phi). Off by default = one shared phi per (cid,pos).
    head_phi::Bool
    phi_min_head_n::Int
    # postestep arm: refit head phis with soft head responsibilities
    # (post_iters E/M rounds on token LLs), then optional token-space EM
    # finetune of the swapped token PCs (tokem_epochs; 0 = refit only).
    post_estep::Bool
    post_iters::Int
    tokem_epochs::Int

    function ProgressiveGrowingConfig(
        num_token_clusters::Int,
        num_sentence_clusters::Int,
        num_hclt_latents::Int,
        num_init_clusters::Int,
        num_final_clusters::Int,
        batch_size::Int,
        max_grow_frac::Float64,
        prune_threshold::Float32,
        token_emission_alpha::Float32;
        em_epochs::Int=50,
        em_pseudocount::Float64=0.1,
        early_stopping::Bool=false,
        early_stop_patience::Int=5,
        min_cid_size::Int=1,
        use_feature_hclt::Bool=false,
        use_restricted_vocab::Bool=false,
        min_vocab_support::Int=8,
        min_vocab_pos_count::Int=20,
        use_direct_tokens::Bool=false,
        adaptive_k::Bool=false,
        min_pts_per_centroid::Int=100,
        head_phi::Bool=false,
        phi_min_head_n::Int=50,
        post_estep::Bool=false,
        post_iters::Int=2,
        tokem_epochs::Int=0,
    )
        new(
            num_token_clusters,
            num_sentence_clusters,
            num_hclt_latents,
            num_init_clusters,
            num_final_clusters,
            batch_size,
            max_grow_frac,
            prune_threshold,
            token_emission_alpha,
            em_epochs,
            em_pseudocount,
            early_stopping,
            early_stop_patience,
            min_cid_size,
            use_feature_hclt,
            use_restricted_vocab,
            min_vocab_support,
            min_vocab_pos_count,
            use_direct_tokens,
            adaptive_k,
            min_pts_per_centroid,
            head_phi,
            phi_min_head_n,
            post_estep,
            post_iters,
            tokem_epochs,
        )
    end
end
