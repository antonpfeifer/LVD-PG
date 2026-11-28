"""Losslessly archive finished LVD models, verifying bytes before retiring raw copies."""
from pathlib import Path
import gzip, hashlib, json, os, shutil, sys

EXP=Path(os.environ['FIXED_EXP'])
shard=int(sys.argv[1])
ledger=EXP/'priority_20261025'/f'archive_{shard}.jsonl'

def digest(path,compressed=False):
    sha=hashlib.sha256()
    opener=gzip.open if compressed else open
    with opener(path,'rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):sha.update(block)
    return sha.hexdigest()

for folder in sorted((EXP/'lvd').iterdir()):
    if not folder.name.isdecimal() or int(folder.name)%4!=shard or not (folder/'DONE').exists():continue
    known={}
    # Keep completed final token.jpc files available at their original paths.
    for name in ['best.jpc','last.jpc','token_init.jpc','cluster.jpc']:
        raw=folder/name
        if not raw.exists():continue
        before=raw.stat();sha=digest(raw);compressed=raw.with_name(raw.name+'.gz')
        if not compressed.exists():
            temporary=compressed.with_name(compressed.name+'.archiving')
            if sha in known:
                os.link(known[sha],temporary)
            else:
                with raw.open('rb') as source,temporary.open('wb') as target:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=target,compresslevel=1,mtime=0) as zipped:
                        shutil.copyfileobj(source,zipped,length=8*1024**2)
                assert digest(temporary,True)==sha
            temporary.replace(compressed)
        assert digest(compressed,True)==sha
        after=raw.stat();assert (before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
        raw.unlink()  # Exact uncompressed bytes remain recoverable from the verified gzip file.
        known[sha]=compressed
        row={'raw_path':str(raw),'archive':str(compressed),'uncompressed_sha256':sha,
             'raw_bytes':before.st_size,'compressed_bytes':compressed.stat().st_size}
        with ledger.open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
