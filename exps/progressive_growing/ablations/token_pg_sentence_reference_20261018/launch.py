"""Submit a single dependency-linked Slurm experiment after successful smoke checks."""
import json
import subprocess
from datetime import datetime, timezone
from util import EXP, atomic_json


def main():
    assert (EXP/'READY_DATA').exists()
    assert (EXP/'READY_SMOKE').exists()
    path=EXP/'jobs.json'
    jobs=json.loads(path.read_text()) if path.exists() else {
        'experiment':str(EXP),'created_utc':datetime.now(timezone.utc).isoformat(),
        'data':47342231,'smoke':47342357,'stages':{}}
    def submit(name,args,script,mode=None,after=None):
        if name in jobs['stages']:return jobs['stages'][name]
        cmd=['sbatch','--parsable','--job-name=tref_'+name,*args]
        if after:cmd.append('--dependency=afterok:'+str(after))
        cmd.append(str(EXP/script))
        if mode:cmd.append(mode)
        result=subprocess.run(cmd,cwd=EXP,check=True,text=True,capture_output=True)
        job=int(result.stdout.strip().split(';')[0])
        jobs['stages'][name]=job
        jobs.setdefault('submission_commands',{})[name]=cmd
        atomic_json(path,jobs)
        print(name,job,flush=True)
        return job
    annotate=submit('annotate',['--array=0-2%1'],'gpu.sh','annotate')
    low=submit('low',['--array=0-31,50-149%3'],'gpu.sh','low',annotate)
    ev=submit('evidence',['--array=0-31,50-149%3'],'gpu.sh','evidence',low)
    top=submit('top',['--array=0-8%2','--mem=128G'],'gpu.sh','top',ev)
    score=submit('score',['--array=0-2%1','--mem=128G'],'gpu.sh','score',top)
    submit('report',[],'report.sh',after=score)


if __name__=='__main__':main()
