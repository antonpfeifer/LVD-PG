"""One authorized GPU experiment, idempotent submission and explicit retries."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume-failed',action='store_true')
    args=parser.parse_args();root=Path(__file__).resolve().parent
    with (root/'submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/'jobs.json';jobs=json.loads(path.read_text()) if path.exists() else []
        if jobs:
            if not args.resume_failed:print(json.dumps(jobs[-1]));return
            prior=jobs[-1]['job_id']
            try:
                active=subprocess.check_output(['squeue','-h','-j',prior,'-o','%T'],text=True,stderr=subprocess.DEVNULL).strip()
            except subprocess.CalledProcessError:
                active=''
            if active:
                raise RuntimeError('Previous experiment job is still active')
            status=subprocess.check_output(['sacct','-n','-X','-j',prior,'--format=State','--parsable2'],text=True).strip()
            if status.split()[0] not in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'}:
                raise RuntimeError(f'Unexpected prior job state: {status}')
        (root/'logs').mkdir(exist_ok=True)
        cmd=['sbatch','--parsable','--nodes=1','--ntasks=1','--cpus-per-task=8','--mem=96G',
             '--partition=gpuh200mini,gpuh200','--gres=gpu:1','--time=12:00:00',
             '--job-name=hmm_original_pg128','--chdir='+str(root),'--output='+str(root/'logs/run_%j.log'),
             str(root/'run.sh')]
        job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Invalid sbatch response')
        jobs.append(dict(job_id=job,command=cmd))
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(jobs,indent=2)+'\n');temp.replace(path)
        print(json.dumps(jobs[-1]),flush=True)


if __name__=='__main__':main()
