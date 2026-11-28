from pathlib import Path
import sys,numpy as np
tag,start,end=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
b=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/temp/temp_wikitext')
ids=np.load(b/'global_indep_cls'/f'clusters_200_sentence_{tag}.npz')['sentence_cls_ids_trn']
task=f'd{tag}_pos50_token800_indep200_init2_final4_abl_fullbest_20261018'
missing=[]
for cid in range(start,end+1):
 n=int(np.count_nonzero(ids==cid))
 if not n:continue
 pc=b/'final_pcs'/task/str(cid)/f'final_pc_{min(4,n)}.jpc'
 log=b/'logs'/task/'tokens'/f'{cid}.log'
 if not pc.is_file() or not log.is_file() or not log.stat().st_size:missing.append(cid)
assert not missing, f'Missing completed clusters: {missing}'
print(f'Coverage verified: {tag}, cids {start}-{end}')
