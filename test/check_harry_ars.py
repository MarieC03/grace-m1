"""Check the first six steps of the 20 MeV production-grid ARS regression.

Use the Z4/WENOZ, PRESS, FOFC run with spacing 0.25, CFL 0.2, Harry table
decay, ken_v3, evolved pairs and imex232 with default opacity. Write scalar integrals
every step and enable pair_trace_iterations for at least three steps.
The compact split regression uses a different domain and mass average.
Build with GRACE_FOFC_M1_SKIP=2 and two ranks. In a fresh run directory
link the five input files named in test/configs/harry_hot_ars.yaml and run

    mpiexec -n 2 /path/to/grace --grace-parfile /path/to/harry_hot_ars.yaml >run.log 2>&1
    python3 /path/to/check_harry_ars.py .
"""
import argparse
import math
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(folder):
    seen = set()
    with (folder / 'run.log').open(errors='replace') as stream:
        for line in stream:
            # MPI can interleave rank output. Check complete records and
            # require coverage of every stage and species across the ranks.
            for body in re.findall(r'\[PAIR_TRACE\]([^\[]*)', line):
                tags = dict(re.findall(r'(\w+)=([^\s]+)', body))
                if not {'iteration', 'phase', 'stage', 'species', 'invalid_EN_cells'} <= tags.keys():
                    continue
                phase = tags['phase']
                if phase == 'explicit-raw':
                    continue  # includes stale ghosts before synchronization
                require(int(tags['invalid_EN_cells']) == 0, body)
                seen.add((int(tags['iteration']), phase, int(tags['stage']), int(tags['species'])))
    for phase, count in [('explicit-after-bc', 3), ('implicit-input', 2)]:
        for i in range(3):
            for stage in range(1, count + 1):
                for species in range(5):
                    key = (i, phase, stage, species)
                    require(key in seen, f'Missing trace {key}')

    def series(name):
        path = folder / 'output_scalar' / (name + '_integral.dat')
        data = [s.split() for s in path.read_text().splitlines()[1:] if s.strip()]
        require(len(data) >= 7, f'Incomplete output in {path}')
        for i, (step, t, value) in enumerate(data[:7]):
            require(int(step) == i and abs(float(t) - i * .05) < 1e-12
                    and math.isfinite(float(value)), f'Invalid row {i} in {path}')
        return [float(row[2]) for row in data[:7]]

    mass = series('dens')
    require(min(mass) > 0, 'Nonpositive mass')
    for name, species, first, last in [('ye', 1, .06582080847, .06602897829),
                                        ('ymu', 3, .02970020868, .02994983176)]:
        matter = series(name + '_star')
        nu, anti = series(f'Nrad{species}'), series(f'Nrad{species+1}')
        total = [a + b - c for a, b, c in zip(matter, nu, anti)]
        drift = max(abs(x - total[0]) for x in total) / mass[0]
        require(drift < 1e-9, f'Excessive {name} family drift')
        for i, expected in [(1, first), (6, last)]:
            mean = matter[i] / mass[i]
            require(abs(mean - expected) < 1e-7, f'Changed {name} at step {i}')
            print(f'{name} step {i} mean {mean:.10g}, peak family drift {drift:.4g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    check(parser.parse_args().folder)
