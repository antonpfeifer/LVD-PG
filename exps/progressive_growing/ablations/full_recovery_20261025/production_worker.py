from pathlib import Path
import os,json,subprocess,sys,numpy as np,re
out=Path(__file__).parent
cids=json.loads((out/'production_plan.json').read_text())[int(sys.argv[1])]
env=dict(os.environ);env['ABL_CIDS']=','.join(map(str,cids))
subprocess.run([env['CONDA_PREFIX']+'/bin/julia','--project='+env['BASE_PATH'],str(out/'production_runner.jl'),'1','200','200','wikitext'],env=env,check=True)
pg=Path(env['BASE_PATH'])/'exps/progressive_growing';temp=pg/'temp/temp_wikitext'
task='pos50_token800_indep200_init2_final4_abl_sent200_tok800'
counts=np.load(temp/'global_indep_cls/clusters_200_sentence.npz')['sentence_cls_ids_trn']
for cid in cids:
 n=int(np.count_nonzero(counts==cid));pc=temp/f'final_pcs/{task}/{cid}/final_pc_{min(4,n)}.jpc';log=temp/f'logs/{task}/tokens/{cid}.log'
 assert pc.exists() and pc.stat().st_size and log.exists() and re.search(r'val:\s*[0-9.eE+-]+',log.read_text()),('Incomplete component',cid)
print('Assigned production components verified',cids)
