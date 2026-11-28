import os,json,hashlib
from pathlib import Path
import numpy as np
E=Path(os.environ['TOKEN_REF_EXP']); C=json.loads((E/'config.json').read_text()); D=Path(C['data_source'])
if (E/'READY_DATA').exists():raise SystemExit(0)
x=np.load(D/'data_train.npy',mmap_mode='r');v=np.load(D/'data_test.npy',mmap_mode='r')
assert x.shape==(8000000,50) and v.shape==(2000000,50)
tr=np.load(E/'top_train_indices.npy');dev=np.load(E/'top_dev_indices.npy');candidates=np.load(E/'evaluation_candidates.npy')
assert len(tr)==20000 and len(dev)==5000 and not np.intersect1d(dev,candidates).size
# Exclude exact sentence duplicates with training, dev and other scored sentences.
def digest(row):return hashlib.sha256(np.ascontiguousarray(row,dtype=np.int32).tobytes()).digest()
seen={digest(row) for row in x}
seen.update(digest(v[i]) for i in dev)
test=[]
for i in candidates:
 row=v[int(i)]; key=digest(row)
 if key in seen:continue
 if not np.any((row>=0)&(row<C['vocabulary'])&(row!=C['pad_id'])):continue
 seen.add(key);test.append(int(i))
 if len(test)==C['evaluation_sentences']:break
assert len(test)==C['evaluation_sentences']
np.save(E/'test_indices.npy',np.array(test,dtype=np.int64))
C['budgets']={};sources={}
for split,a,ids in [('train',x,tr),('dev',v,dev),('test',v,test)]:
 folder=E/'data/sentence';folder.mkdir(parents=True,exist_ok=True)
 raw=np.asarray(a[ids],dtype=np.int32)
 ok=(raw>=0)&(raw<C['vocabulary'])&(raw!=C['pad_id']);lengths=ok.sum(1).astype(np.int64)
 raw[~ok]=-1
 np.save(folder/f'{split}_tokens.npy',raw);np.save(folder/f'{split}_lengths.npy',lengths)
 C['budgets'][split]=int(lengths.sum())
 sources[split]={'sentences':len(ids),'real_tokens':int(lengths.sum()),'indices_sha256':hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()}
for name in ['data_train.npy','data_test.npy','tokenfeat_train.npy']:
 p=D/name;z=np.load(p,mmap_mode='r');sources[name]={'path':str(p),'shape':z.shape,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
(E/'config.json').write_text(json.dumps(C,indent=2));(E/'data_manifest.json').write_text(json.dumps(sources,indent=2))
(E/'READY_DATA').write_text('verified\n')
print(json.dumps(sources),flush=True)
