from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import subprocess
from core import atomic_json, sha256

P = Path(__file__).resolve().parent
C = json.loads((P / 'config.json').read_text())
receipt = P / 'jobs.json'
jobs = json.loads(receipt.read_text()) if receipt.exists() else {'jobs': {}}


def submit(name, script, options=(), args=()):
    if name in jobs['jobs']:
        return jobs['jobs'][name]
    command = ['sbatch', '--parsable', '--export=NONE', '--job-name=f2diag_' + name]
    command += list(options) + [str(P / script)] + list(args)
    jid = subprocess.check_output(command, text=True).strip().split(';')[0]
    jobs['jobs'][name] = jid
    jobs['submitted_at'] = datetime.now(ZoneInfo('Europe/Berlin')).isoformat()
    jobs['remote_directory'] = str(P)
    jobs['config_sha256'] = sha256(P / 'config.json')
    jobs['external_dependencies'] = {'production_components': C['production_low_job'], 'global_production_scoring': C['production_score_job']}
    atomic_json(receipt, jobs)
    return jid


(P / 'logs').mkdir(exist_ok=True)
smoke = submit('smoke', 'smoke.sh')
pilot = submit('pilot', 'component.sh', ['--dependency=afterok:' + smoke, '--array=0-' + str(len(C['pilot_cids'])-1) + '%2'], ['pilot'])
pilot_report = submit('pilot_report', 'report.sh', ['--dependency=afterok:' + pilot], ['pilot'])
full = submit('full', 'component.sh', ['--dependency=afterok:' + ':'.join([smoke, pilot_report, C['production_low_job']]), '--array=1-' + str(C['outer_clusters']) + '%2'], ['full'])
full_report = submit('full_report', 'report.sh', ['--dependency=afterok:' + full], ['full'])
submit('global_comparison', 'report.sh', ['--dependency=afterok:' + ':'.join([full_report, C['production_score_job']])], ['global'])
print(json.dumps(jobs, indent=2))
