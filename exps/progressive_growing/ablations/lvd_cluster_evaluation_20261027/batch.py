from concurrent.futures import ProcessPoolExecutor
import argparse,multiprocessing
from evaluate import component

def run_one(item):
    cid,phase=item
    component(cid,phase)
    return cid

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['lvd','pg'],required=True);p.add_argument('--cids',default='')
    args=p.parse_args();cids=[int(x) for x in args.cids.split(',')] if args.cids else list(range(1,201))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for cid in pool.map(run_one,[(cid,args.phase) for cid in cids]):
            print('Verified component',cid,args.phase,flush=True)
