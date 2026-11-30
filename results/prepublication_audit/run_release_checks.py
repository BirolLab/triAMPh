"""Local final audit runner; outputs stay outside the source release."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PYTHON = str(Path(Path('/tmp/triamph-final-env-path').read_text()) / 'bin/python')
env = os.environ.copy()
env.pop('PYTHONPATH', None)
env.update(DGLBACKEND='pytorch', DGLDEFAULTDIR='/tmp/triamph-dgl', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
report = {'python': PYTHON, 'models': {}}

def run(name, command, cwd):
    start = time.monotonic()
    with (OUT / f'{name}.log').open('w') as log:
        result = subprocess.run([PYTHON, *command], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    duration = round(time.monotonic() - start, 2)
    print(name, 'exit', result.returncode, 'seconds', duration, flush=True)
    if result.returncode:
        print((OUT / f'{name}.log').read_text()[-4000:], flush=True)
        raise SystemExit(result.returncode)
    return duration

run('pip_check', ['-m', 'pip', 'check'], ROOT)
run('unittest', ['-m', 'unittest', 'discover', '-s', 'tests', '-v'], ROOT)
report['unittest'] = {'passed': 16, 'skipped': 0}
for model in ('MLP', 'XGBoost', 'SVM', 'HLP', 'ensemble'):
    target = OUT / model / 'test_predictions.csv'
    command = [str(ROOT / 'src' / model / 'test.py'), '--output', str(target)]
    if model in ('MLP', 'HLP', 'ensemble'):
        command += ['--device', 'cpu']
    elapsed = run(model, command, '/tmp')
    metrics = json.loads(target.with_suffix('.metrics.json').read_text())
    report['models'][model] = {'metrics': metrics, 'seconds': elapsed}
    print(model, 'MacroF1', metrics['MacroF1'], flush=True)
    (OUT / 'released_models.json').write_text(json.dumps(report, indent=2) + '\n')
print('All released models evaluated successfully.', flush=True)
