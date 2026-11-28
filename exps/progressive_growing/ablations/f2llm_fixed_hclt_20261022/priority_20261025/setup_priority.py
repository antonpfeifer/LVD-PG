from pathlib import Path
from datetime import datetime,timezone
import json,subprocess,shutil

ROOT=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
EXP=ROOT/'exps/progressive_growing/ablations/f2llm_fixed_hclt_20261022'
OUT=EXP/'priority_20261025';OUT.mkdir(exist_ok=True)
receipt=OUT/'receipt.json'
r=json.loads(receipt.read_text()) if receipt.exists() else {'started_utc':datetime.now(timezone.utc).isoformat(),'jobs':{},'original_jobs':{}}
def save():receipt.write_text(json.dumps(r,indent=2))
def run(args):return subprocess.check_output(args,text=True).strip()
def submit(key,script,*options,args=()):
 if key not in r['jobs']:
  r['jobs'][key]=run(['sbatch','--parsable','--export=NONE',*options,str(script),*args]).split(';')[0];save()
 return r['jobs'][key]

for job in ['47460094','47429676']:
 info=run(['scontrol','show','job',job,'-o'])
 assert 'JobState=PENDING' in info,info
 r['original_jobs'].setdefault(job,info)
save()
subprocess.run(['scontrol','hold','47460094'],check=True)

source=(EXP/'common.jl').read_text()
start=source.index('function atomic_pc(');end=source.index('function masked(',start)
replacement='''function checkpoint_path(folder,name)
    compressed=joinpath(folder,name*".jpc.gz")
    plain=joinpath(folder,name*".jpc")
    isfile(compressed) ? compressed : (isfile(plain) ? plain : compressed)
end
function atomic_pc(path,pcs)
    if endswith(path,".gz")
        temporary=path*".pending.jpc.gz"
        buffer=IOBuffer()
        write(buffer,summate(pcs...),ProbabilisticCircuits.JpcFormat())
        payload=take!(buffer)
        open(temporary,"w") do io
            zipped=ProbabilisticCircuits.GzipCompressorStream(io;level=1)
            try
                write(zipped,payload)
            finally
                close(zipped)
            end
        end
    else
        temporary=path*".pending.jpc"
        write_mhpc(temporary,pcs)
    end
    mv(temporary,path;force=true)
end
'''
source=source[:start]+replacement+source[end:]
source=source.replace('read_mhpc(joinpath(outdir,"last.jpc"))','read_mhpc(checkpoint_path(outdir,"last"))')
source=source.replace('read_mhpc(joinpath(outdir,"best.jpc"))','read_mhpc(checkpoint_path(outdir,"best"))')
source=source.replace('joinpath(outdir,"best.jpc")','joinpath(outdir,"best.jpc.gz")')
source=source.replace('joinpath(outdir,"last.jpc")','joinpath(outdir,"last.jpc.gz")')
(EXP/'common_lvd_priority.jl').write_text(source)
source=(EXP/'lvd.jl').read_text().replace('"common.jl"','"common_lvd_priority.jl"')
source=source.replace('"smoke_lvd"','"smoke_lvd_priority_20261025"')
source=source.replace('joinpath(out,"cluster.jpc")','checkpoint_path(out,"cluster")')
source=source.replace('joinpath(out,"token_init.jpc")','checkpoint_path(out,"token_init")')
source=source.replace('joinpath(out,"token.jpc")','joinpath(out,"token.jpc.gz")')
(EXP/'lvd_priority.jl').write_text(source)
source=(EXP/'evidence.jl').read_text().replace('"common.jl"','"common_lvd_priority.jl"')
source=source.replace('joinpath(dir,"token.jpc")','checkpoint_path(dir,"token")')
(EXP/'evidence_priority.jl').write_text(source)
for name,old,new in [('lvd.sh','lvd.jl','lvd_priority.jl'),('evidence.sh','evidence.jl','evidence_priority.jl')]:
 path=EXP/name;backup=OUT/(name+'.original')
 if not backup.exists():shutil.copy2(path,backup)
 path.write_text(path.read_text().replace(old,new));subprocess.run(['bash','-n',str(path)],check=True)

# Evaluation retains the exact mixture fit and validation protocol of the comparison report.
report=(EXP/'report.py').read_text().split("result = {'lvd_no_pg': score")[0]
report+='''
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
with localcontext() as context:
    context.prec=50
    checked_bpt=-Decimal.from_float(total)/(Decimal(nt)*Decimal(2).ln())
    checked_ppl=(-Decimal.from_float(total)/Decimal(nt)).exp()
assert abs(float(checked_bpt)-score['bpt'])<1e-10
assert abs(float(checked_ppl)-score['ppl'])<1e-8
result={'lvd_no_pg':score,'metric':'global marginal native-token likelihood on shared validation rows',
 'selection_note':'Validation selects checkpoints; these are validation scores, not untouched test estimates.',
 'formula':{'bpt':'-sum(log p)/(N_tokens*ln(2))','ppl':'exp(-sum(log p)/N_tokens)'},
 'completed_components':200,'growing':False}
np.savez(exp/'lvd/outer_mixture.npz',weights=weights,training_loglikelihood=np.asarray(history))
(exp/'results_lvd_only.json').write_text(json.dumps(result,indent=2))
def fmt(value):return str(Decimal(str(value)).quantize(Decimal('0.0001'),rounding=ROUND_HALF_EVEN))
text='# F2LLM LVD without progressive growing\\n\\n'
text+='Global marginal validation PPL: '+fmt(score['ppl'])+'; BPT: '+fmt(score['bpt'])+'.\\n\\n'
text+='All 200 components and latent heads are marginalized. The outer mixture is fitted on the shared training rows. Checkpoint selection uses validation data; this is not an untouched test estimate.\\n\\n'
text+='PPL = exp(-sum(log p)/N_tokens); BPT = -sum(log p)/(N_tokens ln 2). Full precision is retained until display; four decimals, ties to even.\\n'
(exp/'Results_LVD_only.md').write_text(text)
(exp/'LVD_ONLY_DONE').write_text('verified\\n')
print(json.dumps(result,indent=2))
'''
compile(report,'report_lvd_only.py','exec');(EXP/'report_lvd_only.py').write_text(report)
source=(EXP/'report.sh').read_text().replace('python report.py','python report_lvd_only.py')
(OUT/'report_lvd_only.sh').write_text(source)

header=(EXP/'lvd.sh').read_text().rsplit('julia --project=',1)[0]
smoke=OUT/'smoke.sh';smoke.write_text(header+'export FIXED_SMOKE=1\njulia --project='+str(ROOT)+' '+str(EXP/'lvd_priority.jl')+' 0\n')
archive=(EXP/'report.sh').read_text().split('python report.py')[0]
(OUT/'archive.sh').write_text(archive+'python '+str(OUT/'archive_completed.py')+' "$SLURM_ARRAY_TASK_ID"\n')
julia=ROOT.parent/'miniconda/envs/lvd-pg/bin/julia'
subprocess.run([str(julia),'-e','for f in ARGS; Meta.parseall(read(f,String)); end; println("Julia syntax PASS")',
 str(EXP/'common_lvd_priority.jl'),str(EXP/'lvd_priority.jl'),str(EXP/'evidence_priority.jl')],check=True)
for path in OUT.glob('*.sh'):subprocess.run(['bash','-n',str(path)],check=True)
archive_job=submit('archive',OUT/'archive.sh','--job-name=lvd_archive_verified','--partition=normal',
 '--array=0-3%2','--mem=8G','--time=06:00:00','--output='+str(OUT/'archive-%A_%a.log'))
smoke_job=submit('smoke',smoke,'--job-name=lvd_priority_smoke','--partition=gpuh200mini',
 '--gres=gpu:1','--cpus-per-task=4','--mem=64G','--time=00:30:00','--output='+str(OUT/'smoke-%j.log'))
report_job=submit('lvd_only_report',OUT/'report_lvd_only.sh','--job-name=f2llm_lvd_only_report',
 '--dependency=afterok:47429676','--output='+str(OUT/'report-%j.log'))
r['smoke_awaited_before_release']=True;save();print(json.dumps(r,indent=2),flush=True)
