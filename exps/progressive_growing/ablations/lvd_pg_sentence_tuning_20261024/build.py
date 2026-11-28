from pathlib import Path
import json, hashlib
P=Path(__file__).resolve().parent
REMOTE='/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024'
REF=P/'reference'
s=(REF/'parallel_PG_sentence.jl').read_text()
def change(old,new):
    global s
    assert old in s,old
    s=s.replace(old,new)
s=s.replace('cd(@__DIR__)','cd(ENV["TUNE_WORK"])')
for f in ['split.jl','evaluation_result.jl','pg_config.jl']:
    change(f'include("model/{f}")',f'include("{REMOTE}/reference/model/{f}")')
change('"./src"',f'"{REMOTE}/engine/src"')
change('using VariationalJuice','using VariationalJuice\nusing Random\nusing CUDA\nBase.include(VariationalJuice, "'+REMOTE+'/reference/ablations/bert_sentence_full_20261018/repair/grow_heads_exact.jl")\ninclude("'+REMOTE+'/reference/ablations/recovery_20261024/checkpoint_io.jl")\ninclude("'+REMOTE+'/evidence.jl")')
s=s.replace('write_mhpc(', 'recovery_write_mhpc(').replace('grow_heads_by_flows(', 'VariationalJuice.grow_heads_by_flows_exact(')
change('for cid in run_cids # iteration durch satz-cluster','for cid in run_cids # iteration durch satz-cluster\n        Random.seed!(parse(Int, get(ENV, "TUNE_SEED", "0")) + cid)\n        CUDA.seed!(parse(Int, get(ENV, "TUNE_SEED", "0")) + cid)')
change('        trn_weight = size(trn_data[trn_filter, :], 1)', '        if get(ENV,"TUNE_SMOKE","0")=="1"\n            ti=findall(trn_filter);vi=findall(val_filter)\n            trn_filter .= false;val_filter .= false\n            trn_filter[ti[1:min(256,length(ti))]] .= true\n            val_filter[vi[1:min(32,length(vi))]] .= true\n        end\n        trn_weight = size(trn_data[trn_filter, :], 1)')
change('joinpath("..", "LVD_for_wikitext", "data", "data_$(dataset_label)", data_tag, "model_metadata.json")', 'joinpath(ENV["BASE_PATH"], "exps", "LVD_for_wikitext", "data", "data_$(dataset_label)", data_tag, "model_metadata.json")')
change('function kmeans(trn_features', 'function unlocked_kmeans(trn_features')
# A cross-process lock protects shared, isolated token caches. Locks are released on process death.
pos=s.index('function main(;')
s=s[:pos]+'''function kmeans(args...; kwargs...)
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

'''+s[pos:]
change('init_parameters(fresh; perturbation=0.4)', 'init_parameters(fresh; perturbation=parse(Float64, get(ENV,"PG_INIT_PERTURB","0.4")))')
s=s.replace('param_inertia=0.9, param_inertia_end=0.99', 'param_inertia=parse(Float64,get(ENV,"PG_INERTIA_START","0.9")), param_inertia_end=parse(Float64,get(ENV,"PG_INERTIA_END","0.99"))')
change('sigma=0.2, node_selection_method="percentage"','sigma=parse(Float64,get(ENV,"PG_GROW_SIGMA","0.2")), node_selection_method="percentage"')
change('max(grow_n_clusters / (grow_n_clusters + num_clusters), 0.2)', 'parse(Float64,get(ENV,"PG_NODE_GROW_FRAC",string(max(grow_n_clusters / (grow_n_clusters + num_clusters), 0.2))))')
change('reassign_lls[ids] .+= 1.0', 'reassign_lls[ids] .+= parse(Float64,get(ENV,"PG_REASSIGN_MARGIN","1.0"))')
# Only the fixed development half can influence early stopping. Confirmation rows remain unseen by selection.
change('loglikelihoods(mhbpc, obs_gpu.val, nothing; batch_size=effective_batch_size.val))\n                    -mean', 'loglikelihoods(mhbpc, obs_gpu.val[1:2:end, :], nothing; batch_size=effective_batch_size.val))\n                    -mean')
# Final completion is evidence, not the rounded legacy log. Never allow a skipped component to become a successful trial.
change('if isfile(final_pc_fname) && isfile(token_log_fname)', 'if isfile(final_pc_fname) && isfile(token_log_fname) && isfile(joinpath(ENV["TUNE_WORK"], "evidence", "$(cid).npz"))')
change('    eval_tok = evaluate_pcs(mhbpc_tok,', '    save_tuning_evidence(token_pcs, mhbpc_tok, data_gpu, raw_data, trn_tok_lens, val_tok_lens, effective_batch_size, global_task_id)\n    eval_tok = evaluate_pcs(mhbpc_tok,')
# Flagged token EM must fail visibly; the legacy implementation silently falls back.
change('@warn "token-EM finetune failed ($(typeof(e))); keeping refit PCs" exception=e', 'rethrow(e)')
(P/'engine/src').mkdir(parents=True,exist_ok=True)
(P/'engine/pg.jl').write_text(s)
k=(REF/'src/kmeans.py').read_text().replace('kmeans.niter = 25','kmeans.niter = int(os.environ.get("PG_KM_ITER", "25"))').replace('kmeans.nredo = 1','kmeans.nredo = int(os.environ.get("PG_KM_RESTARTS", "1"))\n    kmeans.seed = int(os.environ.get("PG_KM_SEED", "1234"))')
(P/'engine/src/kmeans.py').write_text(k)
base={
'PG_TOKEN_CLUSTERS':'800','PG_SENT_CLUSTERS':'200','PG_HCLT_LATENTS':'16','PG_INIT_CLUSTERS':'2','PG_FINAL_CLUSTERS':'4',
'PG_BATCH_SIZE':'256','PG_GROW_FRAC':'0.4','PG_PRUNE_TH':'1e-4','PG_TOKEN_ALPHA':'1','PG_EM_EPOCHS':'50','PG_EM_PSEUDOCOUNT':'0.1',
'PG_EARLY_STOP':'0','PG_PATIENCE':'5','PG_MIN_CID':'1','PG_FEATURE_HCLT':'0','PG_RESTRICT_VOCAB':'0','PG_DIRECT_TOKENS':'0',
'PG_ADAPTIVE_K':'0','PG_MIN_PTS_PER_CENTROID':'100','PG_HEAD_PHI':'0','PG_PHI_MIN_HEAD_N':'50','PG_POST_ESTEP':'0',
'PG_POST_ITERS':'2','PG_TOKEM_EPOCHS':'0','PG_DATA_TAG':'10M','PG_INERTIA_START':'0.9','PG_INERTIA_END':'0.99',
'PG_INIT_PERTURB':'0.4','PG_GROW_SIGMA':'0.2','PG_REASSIGN_MARGIN':'1','PG_KM_ITER':'25','PG_KM_RESTARTS':'1','PG_KM_SEED':'1234'}
trials=[{'name':'baseline','env':base.copy(),'changes':{}}]
knobs={
'PG_TOKEN_CLUSTERS':['400','1200'],'PG_HCLT_LATENTS':['8','32'],'PG_INIT_CLUSTERS':['1','4'],
'PG_FINAL_CLUSTERS':['2','8'],'PG_BATCH_SIZE':['128','512'],'PG_GROW_FRAC':['0.2','0.6'],
'PG_PRUNE_TH':['0','1e-5','1e-3'],'PG_TOKEN_ALPHA':['0.1','10'],'PG_EM_EPOCHS':['25','100'],
'PG_EM_PSEUDOCOUNT':['0.01','1'],'PG_INERTIA_START':['0.7','0.95'],'PG_INERTIA_END':['0.95','0.999'],
'PG_INIT_PERTURB':['0.2','0.6'],'PG_GROW_SIGMA':['0.1','0.4'],'PG_REASSIGN_MARGIN':['0','2'],
'PG_NODE_GROW_FRAC':['0.2','0.6'],'PG_FEATURE_HCLT':['1'],'PG_KM_ITER':['50'],'PG_KM_RESTARTS':['3']}
for key,vals in knobs.items():
    for value in vals:
        changes={key:value}
        # Both endpoints must remain ordered; start=0.95 meets the existing 0.99 end.
        trials.append({'name':key.removeprefix('PG_').lower()+'_'+value.replace('.','p').replace('-','m'), 'env':base|changes,'changes':changes})
for name,changes in [
 ('adaptive25',{'PG_ADAPTIVE_K':'1','PG_MIN_PTS_PER_CENTROID':'25'}),
 ('adaptive100',{'PG_ADAPTIVE_K':'1'}),
 ('headphi',{'PG_HEAD_PHI':'1'}),
 ('posterior1',{'PG_POST_ESTEP':'1','PG_POST_ITERS':'1'}),
 ('posterior2',{'PG_POST_ESTEP':'1','PG_POST_ITERS':'2'}),
 ('posterior_tokenem5',{'PG_POST_ESTEP':'1','PG_POST_ITERS':'2','PG_TOKEM_EPOCHS':'5'}),
 ('earlystop2',{'PG_EARLY_STOP':'1','PG_PATIENCE':'2'}),
 ('earlystop5',{'PG_EARLY_STOP':'1','PG_PATIENCE':'5'})]:
    trials.append({'name':name,'env':base|changes,'changes':changes})
(P/'trials.json').write_text(json.dumps(trials,indent=2)+'\n')
(P/'plan.json').write_text(json.dumps({'baseline':base,'screen':{'cluster_quantiles':[0.15,0.4,0.65,0.9],'seed':0,'gpu_concurrency':2},
 'confirmation':{'additional_clusters':12,'seeds':[0,1,2],'minimum_mean_gain_bpt':0.01,'bootstrap_positive_probability':0.95},
 'subsequent_search':{'outer_sentence_clusters':[100,200,400],'token_clusters':[400,800,1200],
 'top_training_rows':[20000,80000],'top_latents':[32,64,128],'top_epochs_per_phase':[10,25,50],'top_batch':[128,256,512]},
 'full_training_gate':'No failures or missing coverage; combined candidate and local neighbors checked; gains stable across disjoint clusters and seeds; complete pilot configurations compared with fully marginalized token likelihood on identical texts; confirmation agrees. Then train on all original 8M training sentences. Do not claim a global optimum.'},indent=2)+'\n')
print(json.dumps({'trials':len(trials),'source_sha256':hashlib.sha256(s.encode()).hexdigest()}))
