"""Check basic donor-cell transport and PLM refinement against exact translation."""
import argparse
import csv
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('executable', type=Path)
parser.add_argument('input', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
errors = {}
for order, cells in ((1, 64), (2, 32), (2, 64)):
    directory = args.output / f'order{order}_{cells}'
    directory.mkdir(parents=True, exist_ok=True)
    summary = directory / 'advection_error.csv'
    summary.unlink(missing_ok=True)
    result = subprocess.run([str(args.executable.resolve()), str(args.input.resolve()),
                             f'amr.n_cell={cells} 8 8', f'dust.gsd.reconstruction_order={order}'],
                            cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
    (directory / 'run.log').write_text(result.stdout)
    assert result.returncode == 0, result.stdout[-4000:]
    with summary.open() as source:
        errors[order, cells] = float(next(csv.DictReader(source))['number_l1_error'])
assert errors[2, 64] > 0 and errors[2, 32] / errors[2, 64] > 2.7, errors
assert errors[2, 64] < errors[1, 64], errors
print('GSD advection L1 errors:', errors)
