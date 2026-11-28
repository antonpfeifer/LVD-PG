from pathlib import Path
import os, json, sys, hashlib, subprocess, shutil, fcntl, time
import numpy as np
P=Path(os.environ['TUNE_ROOT'])
BASE=Path(os.environ['BASE_PATH'])
DATA=BASE/'exps/LVD_for_wikitext/data/data_wikitext/10M'
OLD=BASE/'exps/progressive_growing/temp/temp_wikitext/global_indep_cls'

def atomic_json(path,value):
    # Each writer owns its temporary file; concurrent status snapshots may
    # replace the destination in either order but cannot consume each other's tmp.
    import tempfile
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent,
                delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(value,indent=2)+'\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(16*1024*1024),b''):h.update(block)
    return h.hexdigest()

def prepare():
    with (P/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (P/'data_inventory.json').exists():
            old=json.loads((P/'data_inventory.json').read_text())
            for name,desc in old['files'].items():
                st=(DATA/name).stat()
                assert st.st_size==desc['size'] and st.st_mtime_ns==desc['mtime_ns'],f'Data changed: {name}'
            return old
        files={}
        for name in ['data_train.npy','data_test.npy','sentencefeat_train.npy','sentencefeat_test.npy','tokenfeat_train.npy','tokenfeat_test.npy']:
            p=DATA/name; a=np.load(p,mmap_mode='r'); st=p.stat()
            files[name]={'shape':list(a.shape),'dtype':str(a.dtype),'size':st.st_size,'mtime_ns':st.st_mtime_ns}
            if name.startswith('data_'):files[name]['sha256']=digest(p)
        for split in ['train','test']:
            assert files[f'data_{split}.npy']['shape'][0]==files[f'sentencefeat_{split}.npy']['shape'][0]==files[f'tokenfeat_{split}.npy']['shape'][0]
        ids=np.load(OLD/'clusters_200_sentence.npz')
        tr=ids['sentence_cls_ids_trn'];va=ids['sentence_cls_ids_val']
        assert len(tr)==files['data_train.npy']['shape'][0] and len(va)==files['data_test.npy']['shape'][0]
        nt=np.bincount(tr.astype(int));nv=np.bincount(va.astype(int),minlength=len(nt))
        eligible=[i for i in range(1,len(nt)) if nt[i]>=10000 and nv[i]>=500]
        eligible.sort(key=lambda i:(nt[i],i))
        assert len(eligible)>=20
        cids=[eligible[int(np.rint(q*(len(eligible)-1)))] for q in [.15,.4,.65,.9]]
        assert len(set(cids))==4
        other=[i for i in eligible if i not in cids]
        confirm=[other[int(np.rint(q*(len(other)-1)))] for q in np.linspace(0,1,12)]
        tiny=[i for i in range(1,len(nt)) if nt[i]>=80 and nv[i]>=8]
        assert tiny
        smoke=min(tiny,key=lambda i:abs(int(nt[i])-256))
        out={'data_source':str(DATA),'files':files,'metadata':json.loads((DATA/'model_metadata.json').read_text()),
            'sentence_assignment_sha256':digest(OLD/'clusters_200_sentence.npz'),'screen_cids':cids,'confirmation_cids':confirm,
            'screen_counts':{str(i):{'train':int(nt[i]),'validation':int(nv[i])} for i in cids},'smoke_cid':smoke,
            'validation_partition':'Within each outer cid in source row order: zero-based even rows development, odd rows confirmation. Historical validation exposure is acknowledged.'}
        atomic_json(P/'data_inventory.json',out)
        return out

def cache_for(env, cids):
    key='_'.join(env[k] for k in ['PG_KM_ITER','PG_KM_RESTARTS','PG_KM_SEED'])
    cache=P/'caches'/key; cache.mkdir(parents=True,exist_ok=True)
    with (cache/'COPY_LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        outer=cache/'clusters_200_sentence.npz'
        if not outer.exists():shutil.copy2(OLD/outer.name,outer)
        # Existing annotations preserve baseline targets. New K or optimizer arms get isolated caches.
        if key=='25_1_1234' and env['PG_ADAPTIVE_K']=='0':
            k=int(env['PG_TOKEN_CLUSTERS'])
            for cid in cids:
                for pos in range(1,51):
                    name=f'clusters_{k}_token_pos{pos}_cid{cid}_s200.npz'
                    dst=cache/name; src=OLD/name
                    if src.exists() and not dst.exists():shutil.copy2(src,dst)
    return cache

def require_storage_headroom():
    # A conservative operational reserve, not an estimate of exact model size.
    result=subprocess.run(['/usr/lpp/mmfs/bin/mmlsquota','-u','mpfeife3','scratch'],
                          text=True,capture_output=True,check=True,timeout=30)
    row=next(line.split() for line in result.stdout.splitlines() if line.split()[:2]==['scratch','USR'])
    used,soft,hard,in_doubt=map(int,row[2:6])
    available=hard-used-in_doubt
    reserve=32*1024**2  # KiB: reserve 32 GiB after accounting for in-doubt blocks.
    status={'used_KiB':used,'soft_quota_KiB':soft,'hard_limit_KiB':hard,
            'in_doubt_KiB':in_doubt,'conservative_available_KiB':available,
            'required_reserve_KiB':reserve,'checked_unix':time.time(),
            'formula':'available KiB=hard limit-used-in_doubt; reserve KiB=32*1024^2',
            'assumption':'32 GiB is an operational safety reserve, not a proved worst-case storage requirement.'}
    atomic_json(P/'storage_preflight_latest.json',status)
    assert available>=reserve, 'Insufficient PALMA scratch quota headroom; preserve artifacts and resume this job after capacity is available.'
    assert row[6].lower() not in {'expired','none*'}, 'Scratch soft-quota grace expired; capacity needs recovery before fitting.'


def main():
    require_storage_headroom()
    inventory=prepare()
    mode=sys.argv[1]
    if mode=='prepare':print(json.dumps(inventory,indent=2));return
    if mode=='trial':
        proof=json.loads((P/'cache_validation.json').read_text())
        assert proof['source_sha256']==digest(P/'engine/pg.jl')
        for desc in proof['receipts']:
            assert digest(Path(desc['path']))==desc['sha256'], 'Cache validation receipt changed'
        smoke=json.loads((P/'SMOKE_PASS.json').read_text())
        assert smoke['source_sha256']==digest(P/'engine/pg.jl')
        assert np.isfinite(smoke['cpu_max_error']) and smoke['cpu_max_error']<0.005
    trials=json.loads((P/'trials.json').read_text())
    if mode=='smoke':
        item={'name':'smoke_'+digest(P/'engine/pg.jl')[:8],'env':trials[0]['env']|{'PG_TOKEN_CLUSTERS':'8','PG_HCLT_LATENTS':'2','PG_EM_EPOCHS':'1','PG_FINAL_CLUSTERS':'3'}}
        cids=[inventory['smoke_cid']]
    else:
        item=trials[int(sys.argv[2])];cids=inventory['screen_cids']
    work=P/'runs'/item['name'];work.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(item['env'])
    env.update(TUNE_WORK=str(work),TUNE_SEED='0',ABL_TAG='tune20261024',ABL_CIDS=','.join(map(str,cids)),TUNE_VERIFY='1' if mode=='smoke' else '0',TUNE_SMOKE='1' if mode=='smoke' else '0')
    cache=cache_for(env,cids)
    temp=work/'temp/temp_wikitext';temp.mkdir(parents=True,exist_ok=True)
    target=temp/'global_indep_cls'
    if not target.exists():target.symlink_to(cache,target_is_directory=True)
    identity={'trial':item,'cids':cids,'seed':0,'source_sha256':digest(P/'engine/pg.jl'),
              'evidence_sha256':digest(P/'evidence.jl'),'data_inventory_sha256':digest(P/'data_inventory.json')}
    manifest=work/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==identity,'Source/data changed: use a new run namespace'
    else:atomic_json(manifest,identity)
    args=[str(Path(os.environ['CONDA_PREFIX'])/'bin/julia'),'--project='+str(BASE),str(P/'engine/pg.jl'),'1','200','200','wikitext']
    result=subprocess.run(args,env=env,cwd=work)
    assert result.returncode==0,f'Julia failed: {result.returncode}'
    for cid in cids:
        f=work/'evidence'/f'{cid}.npz'
        assert f.exists(),f'Missing required evidence for cid {cid}'
        z=np.load(f)
        assert np.all(np.isfinite(z['train_ll'])) and np.all(np.isfinite(z['validation_ll']))
        assert z['validation_ll'].shape[0]==len(z['validation_lengths'])
        assert z['train_ll'].shape[0]==len(z['train_lengths'])
    atomic_json(work/'DONE.json',identity|{'completed_unix':time.time()})
    if mode=='smoke':
        atomic_json(P/'SMOKE_PASS.json',{'run':str(work),'source_sha256':identity['source_sha256'],
                    'cpu_max_error':float(np.load(work/'evidence'/f'{cids[0]}.npz')['cpu_max_error'])})
    else:
        subprocess.run([sys.executable,str(P/'summarize.py')],check=True)
if __name__=='__main__':main()
