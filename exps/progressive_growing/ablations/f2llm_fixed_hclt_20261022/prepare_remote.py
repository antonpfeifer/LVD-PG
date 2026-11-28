from pathlib import Path
import hashlib
import json
import os
import subprocess

root = Path('/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg')
pg = root / 'exps/progressive_growing'
exp = pg / 'ablations/f2llm_fixed_hclt_20261022'
source = (exp / 'reference/parallel_PG_sentence.jl').read_text()
helpers = source.split('if get(ENV, "PG_NO_MAIN", "0") != "1"')[0]
helpers = helpers.replace('cd(@__DIR__)', f'cd("{pg}")')
for name in ['split', 'evaluation_result', 'pg_config']:
    helpers = helpers.replace(f'include("model/{name}.jl")', f'include("{pg}/model/{name}.jl")')
(exp / 'reference_helpers.jl').write_text(helpers)
header = f'''#!/bin/bash
#SBATCH --partition=gpuh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output={exp}/logs/%x-%A_%a.log
set -eo pipefail
export JULIA_DEPOT_PATH="${{JULIA_DEPOT_PATH:-}}"
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg
export BASE_PATH={root}
export FIXED_EXP={exp}
export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${{LD_LIBRARY_PATH:-}}"
export FAISS_CPU_ONLY=1 JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd {exp}
'''
(exp / 'logs').mkdir(exist_ok=True)
scripts = {
    'smoke': 'export FIXED_SMOKE=1\njulia --project='+str(root)+' random.jl 0\njulia --project='+str(root)+' lvd.jl 0\n',
    'lvd': f'julia --project={root} lvd.jl "$SLURM_ARRAY_TASK_ID"\n',
    'random': f'julia --project={root} random.jl "$SLURM_ARRAY_TASK_ID"\n',
    'evidence': f'julia --project={root} evidence.jl "$SLURM_ARRAY_TASK_ID"\n',
    'report': 'python report.py\n',
}
for name, body in scripts.items():
    h = header
    if name == 'smoke':
        h = h.replace('--partition=gpuh200', '--partition=gpuh200mini').replace('--mem=128G', '--mem=64G').replace('--time=2-00:00:00', '--time=00:30:00')
    if name == 'random':
        h = h.replace('--time=2-00:00:00', '--time=7-00:00:00')
    if name == 'report':
        h = h.replace('--partition=gpuh200','--partition=normal').replace('#SBATCH --gres=gpu:1\n','')
        h = h.replace('--mem=128G','--mem=16G').replace('--time=2-00:00:00','--time=01:00:00')
    (exp / f'{name}.sh').write_text(h + body)
    subprocess.run(['bash', '-n', str(exp / f'{name}.sh')], check=True)
env = dict(os.environ, BASE_PATH=str(root), FIXED_EXP=str(exp), FAISS_CPU_ONLY='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
python = '/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python'
julia = '/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/julia'
subprocess.run([python, '-m', 'py_compile', *[str(p) for p in exp.glob('*.py') if not p.name.startswith('._')]], check=True, env=env)
subprocess.run([julia, '-e', 'for f in ARGS; Meta.parseall(read(f,String)); println("Syntax PASS ",f); end', *[str(p) for p in exp.glob('*.jl') if not p.name.startswith('._')]], check=True, env=env)
subprocess.run([python, '-c', 'import data,json; print(json.dumps(data.inventory(),indent=2))'], cwd=exp, check=True, env=env)
manifest = {'reference_job': '47281817', 'current_reference_continuation': '47427878',
    'reference_task': 'pos50_token800_indep200_init2_final4_abl_sent200_tok800',
    'teacher': 'codefuse-ai/F2LLM-4B', 'dataset_directory': str(root / 'exps/LVD_for_wikitext/data/data_wikitext/10M'),
    'lvd': {'outer_sentence_groups': 200, 'token_clusters': 800, 'heads_fixed_from_start': 4,
            'hidden_states': 16, 'distillation_epochs': 50, 'native_token_em_max_epochs': 50,
            'growing': False, 'pruning': False, 'outer_mixture_train_samples': 20000},
    'random': {'teacher_grouping': False, 'teacher_token_targets': False, 'teacher_features': False,
               'hidden_states': 128, 'restarts': 3, 'seeds': [20261022,20262022,20263022],
               'native_token_em_max_epochs': 50, 'structure_training_sample': 200000,
               'structure': 'Sparse empirical raw-token mutual-information maximum spanning tree'},
    'common': {'batch_size': 256, 'pseudocount': 0.1, 'inertia': [0.9,0.99],
               'checkpoint_patience': 5, 'min_improvement_bpt': 0.0001,
               'validation_monitor_samples_random': 5000, 'selection': 'validation only',
               'padding': 'missing evidence, excluded from real-token denominator'},
    'paper': 'https://arxiv.org/abs/2210.04398',
    'sources_sha256': {str(p.relative_to(exp)): hashlib.sha256(p.read_bytes()).hexdigest() for p in exp.glob('*.jl')}}
(exp / 'manifest.json').write_text(json.dumps(manifest, indent=2))
jobfile = exp / 'jobs.json'
if jobfile.exists():
    print(jobfile.read_text())
else:
    smoke = subprocess.check_output(['sbatch','--parsable','--export=NONE','--job-name=fixed_hclt_smoke',str(exp/'smoke.sh')], text=True).strip().split(';')[0]
    result = {'smoke': smoke, 'remote_directory': str(exp)}
    jobfile.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
