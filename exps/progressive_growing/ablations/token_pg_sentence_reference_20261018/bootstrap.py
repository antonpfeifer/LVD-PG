"""Prepare isolated source copies and a project pinned to a private Juice snapshot."""
from pathlib import Path
import hashlib
import json
import shutil
from util import EXP, CFG, atomic_json, sha_file

REPO=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')


def main():
    runtime=EXP/'runtime'
    if not (runtime/'SNAPSHOT_READY').exists():
        runtime.mkdir(exist_ok=True)
        for name in ['Project.toml','Manifest.toml']:shutil.copyfile(REPO/name,runtime/name)
        target=runtime/'VariationalJuice.jl';target.mkdir(exist_ok=True)
        shutil.copyfile(REPO/'VariationalJuice.jl/Project.toml',target/'Project.toml')
        for name in ['src','src-jl']:
            shutil.copytree(REPO/'VariationalJuice.jl'/name,target/name,dirs_exist_ok=True)
        hashes={str(p.relative_to(runtime)):sha_file(p) for p in runtime.rglob('*') if p.is_file()}
        atomic_json(runtime/'source_hashes.json',hashes)
        (runtime/'SNAPSHOT_READY').write_text('complete\n')
    engine=EXP/'engine';(engine/'src').mkdir(parents=True,exist_ok=True)
    source=(EXP/'original_pg.jl').read_text()
    code=source.split('\nstart_cid = parse(Int, ARGS[1])')[0]
    assert code.count('cd(@__DIR__)')==1
    code=code.replace('cd(@__DIR__)','cd(ENV["TOKEN_PG_WORK"])')
    code=code.replace('"./src"','joinpath(ENV["TOKEN_REF_EXP"], "engine", "src")')
    assert code.count('trn_head_mask_gpu, 50;')==1
    code=code.replace('trn_head_mask_gpu, 50;','trn_head_mask_gpu, parse(Int, get(ENV, "LOW_EPOCHS", "50"));')
    (engine/'pg.jl').write_text(code)
    km=(EXP/'original_kmeans.py').read_text()
    assert 'kmeans.niter = 25' in km
    km=km.replace('kmeans.niter = 25','kmeans.seed = int(os.environ.get("LOW_SEED", "20261018"))\n    kmeans.niter = 25')
    (engine/'src/kmeans.py').write_text(km)
    atomic_json(EXP/'source_hashes.json',{'original_pg':sha_file(EXP/'original_pg.jl'),
        'isolated_pg':sha_file(engine/'pg.jl'),'kmeans':sha_file(engine/'src/kmeans.py'),
        'runtime_manifest':sha_file(runtime/'Manifest.toml')})
    print('Isolated source and runtime snapshot prepared',flush=True)


if __name__=='__main__':main()
