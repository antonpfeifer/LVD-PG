"""Training-only frozen ModernBERT suffix features and positional clustering."""
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
from util import EXP, CFG, ARMS, atomic_json, chunks


def teacher():
    import torch
    from transformers import AutoModel
    assert torch.cuda.is_available(), 'GPU required'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    model=AutoModel.from_pretrained(CFG['model_snapshot'],local_files_only=True,torch_dtype=torch.float32)
    return model.eval().cuda()


def annotate_tokens(tokens, destination, model, batch):
    import torch
    n,p=tokens.shape;hidden=model.config.hidden_size
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    arrays=[np.lib.format.open_memmap(destination/f'pos{pos+1:02d}.npy',mode='w+',dtype=np.float16,shape=(n,hidden)) for pos in range(p)]
    digests=[hashlib.sha256() for _ in arrays]
    with torch.inference_mode():
        for i,j in chunks(n,batch):
            raw=np.array(tokens[i:j],dtype=np.int64)
            mask=raw>=0
            x=np.where(mask,raw,50283)
            h=model(input_ids=torch.as_tensor(x,device='cuda'),attention_mask=torch.as_tensor(mask,device='cuda')).last_hidden_state.float()
            m=torch.as_tensor(mask,dtype=torch.float32,device='cuda')
            h*=m[:,:,None]
            sums=torch.flip(torch.cumsum(torch.flip(h,[1]),1),[1])
            sizes=torch.flip(torch.cumsum(torch.flip(m,[1]),1),[1]).clamp(min=1)
            out=((sums/sizes[:,:,None])*m[:,:,None]).cpu().numpy().astype(np.float16)
            assert np.isfinite(out).all()
            for pos,a in enumerate(arrays):
                block=np.ascontiguousarray(out[:,pos,:]);a[i:j]=block;digests[pos].update(block.tobytes())
            if i%(batch*50)==0:print(f'annotation {j}/{n}',flush=True)
    for a in arrays:a.flush()
    return {'shape':[n,p,hidden],'position_payload_sha256':[h.hexdigest() for h in digests]}


def fit_position(features, valid, k, seed):
    import faiss
    train=np.ascontiguousarray(features[valid],dtype=np.float32)
    assert len(train)>=k
    d=train.shape[1]
    clustering=faiss.Clustering(d,k);clustering.niter=25;clustering.nredo=1;clustering.seed=seed
    clustering.max_points_per_centroid=256
    resources=None;backend='cpu'
    try:
        resources=faiss.StandardGpuResources()
        config=faiss.GpuIndexFlatConfig();config.useFloat16=False;config.device=0
        index=faiss.GpuIndexFlatL2(resources,d,config);backend='gpu_float32'
    except (AttributeError,RuntimeError):
        index=faiss.IndexFlatL2(d)
    clustering.train(train,index)
    centers=faiss.vector_float_to_array(clustering.centroids).reshape(k,d)
    index.reset();index.add(centers)
    labels=np.empty(len(train),dtype=np.int32)
    for i,j in chunks(len(train),32768):labels[i:j]=index.search(train[i:j],1)[1][:,0]
    assert labels.min()>=0 and labels.max()<k
    return labels,centers,backend


def main(arm):
    assert arm in ARMS and (EXP/'READY_DATA').exists()
    marker=EXP/f'READY_ANNOTATION_{arm}'
    if marker.exists():print('Annotation and clustering already complete');return
    manifest=json.loads((EXP/'manifest.json').read_text())
    folder=EXP/'data'/arm;destination=EXP/'features'/arm
    tokens=np.load(folder/'train_tokens.npy',mmap_mode='r')
    info_path=destination/'annotation.json'
    if not info_path.exists():
        model=teacher()
        info=annotate_tokens(tokens,destination,model,CFG['annotation_batch'])
        info.update({'model_revision':CFG['model_revision'],'train_only':True,'compute_dtype':'float32','storage_dtype':'float16'})
        atomic_json(info_path,info)
        del model;gc.collect()
        import torch
        torch.cuda.empty_cache()
    labels_folder=EXP/'labels'/arm;labels_folder.mkdir(parents=True,exist_ok=True)
    cluster_meta=[]
    for pos,k in enumerate(manifest['arms'][arm]['position_groups']):
        path=labels_folder/f'pos{pos+1:02d}.json'
        if path.exists():cluster_meta.append(json.loads(path.read_text()));continue
        valid=np.flatnonzero(tokens[:,pos]>=0)
        feature=np.load(destination/f'pos{pos+1:02d}.npy',mmap_mode='r')
        lab,centers,backend=fit_position(feature,valid,k,CFG['seed']+pos)
        full=np.full(len(tokens),-1,dtype=np.int32);full[valid]=lab
        np.save(labels_folder/f'pos{pos+1:02d}.npy',full)
        np.save(labels_folder/f'pos{pos+1:02d}_centers.npy',centers)
        counts=np.bincount(lab,minlength=k).astype(np.int64)
        record={'position':pos+1,'requested_groups':k,'counts':counts.tolist(),
                'active_groups':int(np.count_nonzero(counts)),'heads_expected':int(np.minimum(counts,CFG['final_heads']).sum()),
                'backend':backend,'seed':CFG['seed']+pos,
                'labels_sha256':hashlib.sha256(full.tobytes()).hexdigest()}
        atomic_json(path,record);cluster_meta.append(record)
        print(json.dumps(record),flush=True)
        del feature,full,lab,centers;gc.collect()
    atomic_json(labels_folder/'manifest.json',{'positions':cluster_meta,'groups_total':sum(r['active_groups'] for r in cluster_meta)})
    marker.write_text('verified\n')


if __name__=='__main__':
    import sys
    main(ARMS[int(sys.argv[1])])
