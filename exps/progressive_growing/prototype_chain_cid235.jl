# Prototype: latent-chain PC vs flat HCLT on sentence cid 235.
#
# Compares, on IDENTICAL data (cid 235 token-cluster ids, 0-based) and IDENTICAL
# metric code, the production 4-head HCLT (final_pc_4.jpc) against 4 latent
# chains (H=16 hidden states/position, order-1, trained with the same joint
# multi-head EM call/hyperparameters as low-level training). Head partition
# for chain EM = best-head assignment under the trained prod PC (self-
# consistent for converged hard EM; conservative bias: partition is
# tree-fitted, so chains must win despite it).
# Kill criterion: chain best-head val bpd >= prod best-head val bpd - 0.1.
using PyCall
using NPZ
using Printf
using Statistics: mean
using Random
using CUDA
using VariationalJuice

np = pyimport("numpy")

const CID = 235
const K = 200            # token clusters (eff_k for cid 235)
const H = 16             # hidden states per position (matches default latents)
const NHEADS = 4
const NPOS = 50
const EPOCHS = 50        # low-level default
const BATCH_TRN = 256
const BATCH_EV = 1024
const RESTARTS = (0, 1)
# Published prod cl bpd (head-weighted): trn 3.6372 / val 3.6730.

function load_cid_matrix(gdir, key::String)
    p1 = joinpath(gdir, "clusters_$(K)_token_pos1_cid$(CID).npz")
    n = length(NPZ.npzread(p1)[key])
    M = zeros(Int32, n, NPOS)
    for pos in 1:NPOS
        d = NPZ.npzread(joinpath(gdir, "clusters_$(K)_token_pos$(pos)_cid$(CID).npz"))
        M[:, pos] .= Int32.(d[key]) .- Int32(1)
    end
    @assert minimum(M) >= 0 && maximum(M) < K "cluster ids outside 0:$(K-1)"
    M
end

# One latent chain (HMM-style): h_i = sum over H regimes; each regime =
# emission(x_i) x transition-mix over previous step's regime subcircuits.
# Smooth + decomposable by construction (scopes partition along the chain).
function build_chain(npos::Int, H::Int, K::Int)
    emis(i) = [PlainInputNode(i, Categorical(K)) for _ in 1:H]
    prev_states = emis(1)
    Hprev = summate(prev_states)
    for i in 2:npos
        ei = emis(i)
        cur = [multiply([ei[h], summate(prev_states)]) for h in 1:H]
        Hprev = summate(cur)
        prev_states = cur
    end
    Hprev
end

function bpd_report(name, lls)
    m_all = -mean(lls) / log(2.0) / NPOS
    best = findmax(lls; dims=2)[1]
    m_best = -mean(best) / log(2.0) / NPOS
    println(@sprintf("  - %-24s mean-all %8.4f | best-head %8.4f", name, m_all, m_best))
    (m_all, m_best)
end

function parse_arg(flag, default, T)
    idx = findfirst(==(flag), ARGS)
    idx === nothing && return default
    idx == length(ARGS) && error("Missing value for $(flag)")
    T == String ? ARGS[idx+1] : parse(T, ARGS[idx+1])
end

function main()
    select_gpu(0)
    repo_exps = normpath(joinpath(@__DIR__, ".."))
    temp_wikitext = joinpath(repo_exps, "progressive_growing", "temp", "temp_wikitext")
    gdir = joinpath(temp_wikitext, "global_indep_cls")

    println("======= loading cid $(CID) token-cluster data =======")
    trn = load_cid_matrix(gdir, "sentence_cls_ids_trn")
    val = load_cid_matrix(gdir, "sentence_cls_ids_val")
    println("  - trn: $(size(trn)) val: $(size(val))")
    dtrn = cu(trn)
    dval = cu(val)
    Hloc = parse_arg("--H", H, Int)
    PSEUDO = parse_arg("--pseudo", 0.1, Float64)
    MODE = parse_arg("--mode", 1, Int)
    @assert MODE == 1 || MODE == 2
    if MODE == 2
        to_pairs(M) = begin
            B = zeros(Int32, size(M, 1), NPOS ÷ 2)
            for j in 1:(NPOS ÷ 2)
                B[:, j] .= M[:, 2*j-1] .* Int32(K) .+ M[:, 2*j]
            end
            B
        end
        trn_data, val_data = to_pairs(trn), to_pairs(val)
        Kloc, NV = K * K, NPOS ÷ 2
        println("  - pairs mode: data $(size(trn_data))/$(size(val_data)), K=$(Kloc)")
    else
        trn_data, val_data = trn, val
        Kloc, NV = K, NPOS
    end
    dtrn_m = cu(trn_data)
    dval_m = cu(val_data)

    println("======= baseline: prod final_pc_4 for cid $(CID) =======")
    prod_pcs = read_mhpc(joinpath(temp_wikitext, "final_pcs",
        "pos50_token200_indep400_init2_final4", string(CID), "final_pc_4.jpc"))
    @assert length(prod_pcs) == NHEADS
    mhbpc0 = CuMultiHeadBitsProbCircuit(prod_pcs)
    _, p_best_trn = bpd_report("prod-pc trn",
        Array(loglikelihoods(mhbpc0, dtrn, nothing; batch_size=BATCH_EV)))
    _, p_best_val = bpd_report("prod-pc val",
        Array(loglikelihoods(mhbpc0, dval, nothing; batch_size=BATCH_EV)))
    println("  - published prod cl (head-weighted): trn 3.6372 / val 3.6730")
    @assert p_best_val <= 3.6730 + 1e-3 "best-head must beat head-weighted avg; data prep suspect"

    println("======= head partition: prod-PC best heads on train =======")
    llt = Array(loglikelihoods(mhbpc0, dtrn, nothing; batch_size=BATCH_EV))
    assign = [I[2] for I in findmax(llt; dims=2)[2][:]]
    counts = [sum(assign .== h) for h in 1:NHEADS]
    println("  - head shares: $(counts) / $(length(assign))")
    mask = zeros(Float32, size(trn, 1), NHEADS)
    for (i, h) in enumerate(assign)
        mask[i, h] = 1.0f0
    end
    mask_gpu = cu(mask)

    println("======= chains: build + EM + eval (mode=$(MODE), H=$(Hloc), K=$(Kloc), pseudo=$(PSEUDO), $(NHEADS) heads) =======")
    results = []
    for s in RESTARTS
        println("  - restart seed $(s)")
        Random.seed!(s)
        chains = [build_chain(NV, Hloc, Kloc) for _ in 1:NHEADS]
        init_parameters(chains; perturbation=0.4)
        mhbpc = CuMultiHeadBitsProbCircuit(chains)
        t = @elapsed mini_batch_em_for_multihead_pc(mhbpc, dtrn_m, mask_gpu, EPOCHS;
            batch_size=BATCH_TRN, pseudocount=PSEUDO, soft_reg=0.0, soft_reg_width=3,
            param_inertia=0.9, param_inertia_end=0.99)
        update_parameters(mhbpc)
        println(@sprintf("    EM done (%.1fs)", t))
        _, c_best_trn = bpd_report("chain seed$(s) trn",
            Array(loglikelihoods(mhbpc, dtrn_m, nothing; batch_size=BATCH_EV)))
        _, c_best_val = bpd_report("chain seed$(s) val",
            Array(loglikelihoods(mhbpc, dval_m, nothing; batch_size=BATCH_EV)))
        push!(results, (s, c_best_trn, c_best_val))
    end

    println("======= verdict =======")
    println(@sprintf("  prod-PC best-head: trn %.4f val %.4f", p_best_trn, p_best_val))
    for (s, bt, bv) in results
        println(@sprintf("  chain seed%-2d best-head: trn %.4f val %.4f (dval=%+.4f)", s, bt, bv, bv - p_best_val))
    end
    best = minimum(r[3] for r in results)
    if best < p_best_val - 0.1
        println("  VERDICT: CHAIN WINS (val gain > 0.1) -> generalize to per-cid construction")
    elseif best > p_best_val + 0.1
        println("  VERDICT: CHAIN LOSES (val worse by > 0.1) -> kill the idea")
    else
        println("  VERDICT: UNCLEAR (|delta| <= 0.1) -> needs order-2 / bigger H before judging")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
