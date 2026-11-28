"""Isolate the real parallel_PG.jl; modify only its HMM/data/runner seams."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
REPO=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
SOURCE=REPO/'exps/progressive_growing/ablations/lvd_original_reproduction_20261018'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def replace_one(code,old,new):
    if code.count(old)!=1:raise ValueError(f'Expected one source seam: {old[:100]!r}')
    return code.replace(old,new,1)


def adapt(original):
    code=original.split('\nstart_cid = parse(Int, ARGS[1])')[0]
    code=replace_one(code,'cd(@__DIR__)','cd(ENV["HMM_PG_WORK"])')
    code=replace_one(code,'"./src"','joinpath(ENV["HMM_PG_EXP"],"engine","src")')
    code=replace_one(code,'wikitext_num_cats=nothing\n)',
        'wikitext_num_cats=nothing, initial_pcs=nothing, initial_labels=nothing, on_phase=nothing, on_probe=nothing, skip_first_training=false\n)')
    a=code.index('    # Perform initial KMeans clustering',code.index('function progressive_growing('))
    b=code.index('    # Generate initial structure',a)
    code=code[:a]+'''    # Reuse the already completed BERT suffix labels and HMM heads.
    @assert initial_pcs !== nothing && initial_labels !== nothing
    trn_cls_ids = Int.(copy(initial_labels))
    val_cls_ids = Int[]
    @assert length(trn_cls_ids) == num_trn_examples
    @assert minimum(trn_cls_ids) >= 1 && maximum(trn_cls_ids) <= num_init_clusters

'''+code[b:]
    a=code.index('    if !isfile(init_pc_fname)',code.index('function progressive_growing('))
    b=code.index('    ##### Main loop #####',a)
    code=code[:a]+'''    pcs = initial_pcs
    @assert length(pcs) == num_init_clusters

'''+code[b:]
    code=replace_one(code,'trn_head_mask_gpu, 50;',
                      'trn_head_mask_gpu, parse(Int, ENV["PG_PHASE_EPOCHS"]);')
    code=replace_one(code,'        lls = mini_batch_em_for_multihead_pc(',
        '        lls = [NaN]\n        if !(skip_first_training && iter == num_init_clusters)\n'
        '        if iter == num_init_clusters && on_probe !== nothing\n'
        '            on_probe(pcs, trn_cls_ids, "before_em")\n        end\n'
        '        lls = mini_batch_em_for_multihead_pc(')
    code=replace_one(code,'        update_parameters(mhbpc)\n',
        '        update_parameters(mhbpc)\n'
        '        if iter == num_init_clusters && on_probe !== nothing\n'
        '            on_probe(pcs, trn_cls_ids, "after_em")\n        end\n'
        '        end\n')
    a=code.index('        ## Step 2: prune multi-head PC')
    b=code.index('        ## Step 3: evaluate and re-assign cluster ids',a)
    code=code[:a]+'''        # Pruning disabled for this experiment at the user's request.
        println("> Pruning disabled; retaining all nodes and edges.")

'''+code[b:]
    code=replace_one(code,'        if length(c) == 1',
        '        on_phase !== nothing && on_phase(pcs, trn_cls_ids, iter)\n\n        if length(c) == 1')
    code=replace_one(code,'''            if length(pcs) >= c[1] && !isfile(final_pc_fname)
                write_mhpc(final_pc_fname, pcs)
                break
            end''','''            if length(pcs) >= c[1]
                if !isfile(final_pc_fname)
                    write_mhpc(final_pc_fname, pcs)
                end
                break
            end''')
    # Original head-growth budget may otherwise overshoot K, or save a K-named
    # checkpoint early when the 8000-examples heuristic cannot add even one head.
    code=replace_one(code,'rand_max = min(num_final_clusters, 2 * length(grow_cls_true), thr1)',
        'rand_max = min(length(grow_cls_true) + num_final_clusters - num_clusters, 2 * length(grow_cls_true), thr1)')
    a=code.index('            if rand_min > rand_max',code.index('function progressive_growing('))
    b=code.index('            target_n_clusters = rand_min',a)
    code=code[:a]+'''            # At least one nonempty selected cluster can be split. The 8000
            # heuristic is a preference, not permission to claim K prematurely.
            rand_max = max(rand_min, rand_max)
'''+code[b:]
    code=replace_one(code,'        grow_n_clusters = target_n_clusters - length(grow_cls_true)',
        '        grow_n_clusters = min(target_n_clusters - length(grow_cls_true), num_final_clusters - num_clusters)\n'
        '        target_n_clusters = length(grow_cls_true) + grow_n_clusters')
    code=replace_one(code,'            @assert length(pcs) == num_clusters + grow_n_clusters',
        '            # The original flow operator can leave some selected roots unsplit.\n'
        '            # Keep its output intact and let reclustering create exactly the\n'
        '            # number of new labels that the operator actually returned.\n'
        '            actual_grown = length(pcs) - num_clusters\n'
        '            @assert actual_grown > 0 "Flow growth did not split any selected root"\n'
        '            grow_n_clusters = actual_grown\n'
        '            target_n_clusters = length(grow_cls_true) + actual_grown')
    code=replace_one(code,'    trn_bpd, val_bpd\nend\n',
        '    @assert length(pcs) == num_final_clusters "PG ended before the requested head count"\n'
        '    pcs, trn_cls_ids\nend\n')
    return code


def main():
    engine=ROOT/'engine'
    (engine/'src').mkdir(parents=True,exist_ok=True)
    path=REPO/'exps/progressive_growing/parallel_PG.jl'
    original=path.read_text()
    adapted=adapt(original)
    (engine/'parallel_PG.original.jl').write_text(original)
    (engine/'parallel_PG.jl').write_text(adapted)
    (ROOT/'reuse.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),adapted.splitlines(True),
                                       fromfile='parallel_PG.original.jl',tofile='engine/parallel_PG.jl')))
    km=REPO/'exps/progressive_growing/src/kmeans.py'
    shutil.copyfile(km,engine/'src/kmeans.py')
    runtime=ROOT/'runtime'
    if not (runtime/'READY').exists():
        runtime.mkdir(exist_ok=True)
        for name in ('Project.toml','Manifest.toml'):shutil.copyfile(REPO/name,runtime/name)
        target=runtime/'VariationalJuice.jl'
        target.mkdir(exist_ok=True)
        shutil.copyfile(REPO/'VariationalJuice.jl/Project.toml',target/'Project.toml')
        for name in ('src','src-jl'):
            shutil.copytree(REPO/'VariationalJuice.jl'/name,target/name,dirs_exist_ok=True)
        (runtime/'READY').write_text('isolated\n')
    records=dict(pruning=False,original_parallel_pg=sha(path),adapted_parallel_pg=sha(engine/'parallel_PG.jl'),
                 original_kmeans=sha(km),reused_kmeans=sha(engine/'src/kmeans.py'),
                 original_flow_grow=sha(REPO/'VariationalJuice.jl/src-jl/multi_head_pc/transformation.jl'),
                 reused_flow_grow=sha(runtime/'VariationalJuice.jl/src-jl/multi_head_pc/transformation.jl'),
                 source_hmm=sha(SOURCE/'hmm.py'),baseline_checkpoint=sha(SOURCE/'results/lvd_h128_seed20261018/resume.pt'))
    (ROOT/'reuse_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records),flush=True)


if __name__=='__main__':main()
