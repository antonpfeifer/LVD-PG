# Read-only evaluation of historical and seeded-control checkpoints. No EM,
# clustering, checkpoint overwrite, or historical-source execution occurs here.
ENV["PG_NO_MAIN"] = "1"
ENV["TUNE_VERIFY"] = "1"
include(joinpath(ENV["PARENT_TUNE_ROOT"], "engine", "pg.jl"))

py"""
import json as _json
from pathlib import Path as _Path
_audit = _Path(__file__).parent if '__file__' in globals() else None
def audit_inputs(root, parent, cid):
    root = _Path(root)
    parent = _Path(parent)
    inventory = _json.loads((root / 'data_inventory.json').read_text())
    cache = parent / 'caches/25_1_1234'
    with _np.load(cache / 'clusters_200_sentence.npz') as labels:
        tr = _np.flatnonzero(labels['sentence_cls_ids_trn'] == cid)
        va = _np.flatnonzero(labels['sentence_cls_ids_val'] == cid)
    data = _Path(inventory['data_source'])
    raw_tr = _np.ascontiguousarray(_np.load(data / 'data_train.npy', mmap_mode='r')[tr], dtype=_np.int32)
    raw_va = _np.ascontiguousarray(_np.load(data / 'data_test.npy', mmap_mode='r')[va], dtype=_np.int32)
    tok = _np.empty(raw_tr.shape, dtype=_np.int32)
    for pos in range(1, 51):
        with _np.load(cache / f'clusters_800_token_pos{pos}_cid{cid}_s200.npz') as z:
            ids = z['sentence_cls_ids_trn']
            assert len(ids) == len(raw_tr) and ids.min() >= 1 and ids.max() <= 800
            tok[:, pos-1] = ids - 1
    return raw_tr, raw_va, tok
"""

function evaluate_cid(cid)
    root = ENV["AUDIT_ROOT"]
    parent = ENV["PARENT_TUNE_ROOT"]
    values = pycall(py"audit_inputs", Tuple{Array{Int32,2},Array{Int32,2},Array{Int32,2}}, root, parent, cid)
    raw = Split(Int32.(Array(values[1])), Int32.(Array(values[2])))
    token_ids = Int32.(Array(values[3]))
    @assert size(raw.trn) == size(token_ids)
    inventory = pyimport("json").loads(read(joinpath(root, "data_inventory.json"), String))
    md = inventory["metadata"]
    pad_id, vocab_size = Int(md["pad_token_id"]), Int(md["vocab_size"])
    data_gpu = Split(cu(mask_pads_to_missing(raw.trn, pad_id, vocab_size)),
                     cu(mask_pads_to_missing(raw.val, pad_id, vocab_size)))
    tr_lens, va_lens = count_real_tokens(raw.trn, pad_id, vocab_size), count_real_tokens(raw.val, pad_id, vocab_size)
    batch = Split(128, 128)
    # Emissions fit on all of the same group's original training tokens only.
    phi = fit_token_emissions(raw.trn, token_ids; num_token_clusters=800,
                             vocab_size=vocab_size, alpha=1.0f0, pad_id=pad_id)
    identities = pyimport("json").loads(read(joinpath(root, "input_identity.json"), String))
    for kind in ["historical", "control"]
        path = String(identities["checkpoints"][string(cid)][kind]["path"])
        pcs = read_mhpc(path)
        @assert length(pcs) == 4 "Historical/control checkpoint has a different head count"
        for pc in pcs
            foreach(pc) do n
                if isinput(n)
                    @assert length(dist(n).logps) == 800 "Checkpoint token-label support differs"
                end
            end
        end
        views = compile_token_view(phi, pcs)
        token_pcs = get_token_pcs(pcs, 50, views)
        mh = CuMultiHeadBitsProbCircuit(token_pcs)
        ENV["TUNE_WORK"] = joinpath(root, "runs", kind)
        save_tuning_evidence(token_pcs, mh, data_gpu, raw, tr_lens, va_lens, batch, cid)
        println("Verified native CPU/GPU likelihood and all-missing normalization: $(kind), cid $(cid)")
        mh = nothing; token_pcs = nothing; views = nothing; pcs = nothing
        GC.gc(); CUDA.reclaim()
    end
    CUDA.unsafe_free!(data_gpu.trn); CUDA.unsafe_free!(data_gpu.val)
    nothing
end

for cid in parse.(Int, ARGS)
    evaluate_cid(cid)
    GC.gc(); CUDA.reclaim()
end
