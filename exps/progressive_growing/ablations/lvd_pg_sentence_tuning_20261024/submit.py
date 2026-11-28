from pathlib import Path
import subprocess, json,os
P=Path(os.environ['TUNE_ROOT'])
(P/'logs').mkdir(exist_ok=True)
receipt=P/'jobs.json'
j=json.loads(receipt.read_text()) if receipt.exists() else {}
def submit(name,script,*args):
    if name not in j:
        j[name]=subprocess.check_output(['sbatch','--parsable','--export=NONE','--job-name=lvd_tune_'+name,*args,str(P/script)],text=True).strip().split(';')[0]
        receipt.write_text(json.dumps(j,indent=2)+'\n')
    return j[name]
smoke=submit('smoke','smoke.sh')
baseline=submit('baseline','gpu.sh','--dependency=afterok:'+smoke)
count=len(json.loads((P/'trials.json').read_text()))
submit('screen','gpu.sh','--dependency=afterok:'+baseline,'--array=1-'+str(count-1)+'%2')
print(json.dumps(j,indent=2))
