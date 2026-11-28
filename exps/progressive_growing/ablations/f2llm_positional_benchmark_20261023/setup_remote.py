from pathlib import Path
import json,shutil,hashlib,subprocess
R=Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg');E=R/'exps/progressive_growing/ablations/f2llm_positional_benchmark_20261023'
old=R/'exps/progressive_growing/ablations/token_pg_sentence_reference_20261018'
if (E/'jobs.json').exists():print((E/'jobs.json').read_text());raise SystemExit(0)
(E/'logs').mkdir(exist_ok=True);(E/'smoke').mkdir(exist_ok=True)
# Reuse the full-ID original engine, not the old ModernBERT fits/data.
if not (E/'engine').exists():shutil.copytree(old/'engine',E/'engine')
if not (E/'runtime').exists():
 runtime=E/'runtime';runtime.mkdir()
 for name in ['Project.toml','Manifest.toml']:shutil.copy2(R/name,runtime/name)
 juice=runtime/'VariationalJuice.jl';juice.mkdir();shutil.copy2(R/'VariationalJuice.jl/Project.toml',juice/'Project.toml')
 for name in ['src','src-jl']:shutil.copytree(R/'VariationalJuice.jl'/name,juice/name)
prod=R/'exps/progressive_growing/ablations/f2llm_sent200_tok800_resume_20261022/top.jl'
s=prod.read_text();(E/'production_top_functions.jl').write_text(s)
# Native production training saves a single root; the scorer reads that root directly.
assert 'rethrow(e) # Never train' in s and 'refusing to refit' in s
checks=[]
for path in E.glob('*.sh'):subprocess.run(['bash','-n',str(path)],check=True)
for path in E.glob('*.py'):compile(path.read_text(),str(path),'exec')
julia='/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/julia'
subprocess.run([julia,'-e','for p in ARGS; Meta.parseall(read(p,String)); end; println("All Julia sources parse")',*[str(p) for p in E.glob('*.jl')]],check=True)
hashes={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in E.rglob('*') if p.is_file() and p.suffix in ['.jl','.py','.sh','.toml']}
(E/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
jobs={'experiment':str(E),'production_low_job':'47427878','production_top_job':'47427879','stages':{}}
def submit(name,script,args=(),mode=None,after=None):
 cmd=['sbatch','--parsable','--export=NONE','--job-name=f2pos_'+name,*args]
 if after:cmd+=['--dependency=afterok:'+':'.join(map(str,after))]
 cmd+=[str(E/script)]
 if mode:cmd+=[mode]
 j=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs['stages'][name]=j
 (E/'jobs.json').write_text(json.dumps(jobs,indent=2));print(name,j,flush=True);return j
p=submit('prepare','gpu.sh',mode='prepare')
l=submit('low','gpu.sh',['--array=0-49%2'],mode='low',after=[p])
e=submit('evidence','gpu.sh',['--array=0-49%2'],mode='evidence',after=[l])
t=submit('top','gpu.sh',mode='top',after=[e])
s=submit('production_score','gpu.sh',mode='production_score',after=[p,'47427879'])
submit('report','report.sh',after=[t,s])
print(json.dumps(jobs),flush=True)
