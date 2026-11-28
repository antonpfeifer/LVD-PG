from pathlib import Path
import numpy as np
b=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/temp/temp_wikitext')
c=np.load(b/'global_indep_cls/clusters_200_sentence.npz')['sentence_cls_ids_trn']
missing=[]
for cid in range(1,201):
 n=int(np.count_nonzero(c==cid))
 if not n:continue
 pc=b/'final_pcs'/'pos50_token800_indep200_init2_final4_abl_sent200_tok800'/str(cid)/f'final_pc_{min(4,n)}.jpc'
 log=b/'logs'/'pos50_token800_indep200_init2_final4_abl_sent200_tok800'/'tokens'/f'{cid}.log'
 if not pc.is_file() or not log.is_file() or not log.stat().st_size:missing.append(cid)
assert not missing, f'Missing completed sentence clusters: {missing}'
print('All 200 sentence clusters have completed low-level artifacts',flush=True)
