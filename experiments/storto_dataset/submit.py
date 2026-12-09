"""Submit sequential calendar-year teacher jobs and a dependent dataset build."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
scripts = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(scripts / 'check_inputs.py')], check=True)
run = scripts / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
run.mkdir()
(run / 'source').mkdir()
shutil.copytree(root / 'veros_control', run / 'source/veros_control',
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
for name in ('teacher.slurm', 'finalize.slurm', 'input_manifest.json'):
    shutil.copy2(scripts / name, run / name)
source_hashes = {str(p.relative_to(run / 'source')): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (run / 'source').rglob('*.py')}
(run / 'source_sha256.json').write_text(json.dumps(source_hashes, indent=2))
record = {'run': str(run), 'jobs': [], 'calendar': '360_day', 'years': [2000, 2020]}
def submit(name, script, arguments, dependency=None):
    command = ['sbatch', '--parsable', '--job-name=' + name,
               '--output=' + str(run / (name + '_%j.out')),
               '--error=' + str(run / (name + '_%j.err'))]
    if dependency:
        command += ['--dependency=afterok:' + dependency, '--kill-on-invalid-dep=yes']
    result = subprocess.check_output(command + [str(run / script), str(run)] + arguments, text=True).strip()
    job = result.split(';')[0]
    if not job.isdigit():raise RuntimeError('Unexpected sbatch response: ' + result)
    record['jobs'].append({'name': name, 'job_id': job, 'afterok': dependency})
    (run / 'submission.json').write_text(json.dumps(record, indent=2))
    print(name, job, 'afterok=' + str(dependency), flush=True)
    return job

previous = None
for year in range(2000, 2021):
    previous = submit(f'storto-{year}', 'teacher.slurm', [str((year - 1999) * 8640)], previous)
submit('storto-dataset', 'finalize.slurm', [], previous)
print('RUN_DIRECTORY', run)
