"""Check collision/drag budgets and checkpoint continuation of the same trajectory."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('executable', type=Path)
parser.add_argument('input', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
# A fresh directory prevents a previous checkpoint or CSV from satisfying this run.
run_directory = Path(tempfile.mkdtemp(prefix='run_', dir=args.output.resolve()))
results = {}
for name, options in [('collisions', []), ('coupled', ['problem.drag=1']),
                      ('checkpoint', ['problem.drag=1', 'stop_time=0.005', 'suppress_output=0', 'checkpoint_interval=2']),
                      ('restart', ['problem.drag=1', f'restartfile={run_directory / "checkpoint/chk0000002"}'])]:
    directory = run_directory / name
    directory.mkdir()
    result = subprocess.run([str(args.executable.resolve()), str(args.input.resolve()), *options], cwd=directory,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    (directory / 'run.log').write_text(result.stdout)
    assert result.returncode == 0, result.stdout[-4000:]
    with (directory / 'evolution.csv').open() as source:
        results[name] = {row['name']: float(row['value']) for row in csv.DictReader(source)}
    assert all(math.isfinite(value) for value in results[name].values()), results[name]
assert results['coupled'].keys() == results['restart'].keys()
error = max(abs(results['coupled'][key] - results['restart'][key]) for key in results['coupled'])
assert error < 1.e-12, error
print(f'Restart state/budget difference: {error:.17g}; outputs: {run_directory}')
