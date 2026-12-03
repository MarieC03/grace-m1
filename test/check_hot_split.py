"""External regression for the 20 MeV star at spacing 0.25 and CFL 0.2.

Use the five-species Cowling build with MC2 radiation, temperature
reconstruction, FOFC and pair kernels. In a fresh directory link the five data files
named in test/configs/harry_hot_split.yaml and run

    mpiexec -n 2 /path/to/grace --grace-parfile /path/to/harry_hot_split.yaml >run.log 2>&1
    python3 /path/to/check_hot_split.py .

For Z4 with WENOZ radiation, pressure reconstruction and GRACE_FOFC_M1_SKIP=2,
pass --z4 to select the corresponding reference means.
For the extrapolated regression use the Z4 build, change time_stepper to
imex_split2 in a copy of the same input and pass --z4 --split2.

The drift tolerance applies to this short compact star only. Boundary
fluxes are included. This test checks stability and exchange bookkeeping.
"""
import argparse
import math
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(folder, z4, split2=False):
    seen = set()
    fermi = 0
    with (folder / 'run.log').open(errors='replace') as stream:
        for line in stream:
            if '[PAIR_TRACE]' not in line and '[PAIR_FERMI]' not in line:
                continue
            tags = dict(re.findall(r'(\w+)=([^\s]+)', line))
            if '[PAIR_TRACE]' in line:
                require(int(tags['invalid_EN_cells']) == 0, line)
                seen.add((int(tags['iteration']), tags['phase'],
                          int(tags['stage']), int(tags['species'])))
            elif tags.get('frame') == 'comoving':
                require(0 <= float(tags['min_energy_over_energy']) <= 1 + 1e-8, line)
                fermi += 1
    require(fermi, 'Missing comoving diagnostics')
    for phase, count in [('explicit-before-aux', 3), ('implicit-raw', 2)]:
        for i in range(6):
            for stage in range(1, count + 1):
                for species in range(5):
                    key = (i, phase, stage, species)
                    require(key in seen, f'Missing stage {key}')

    def series(name):
        path = folder / 'output_scalar' / (name + '.dat')
        rows = [s.split() for s in path.read_text().splitlines()[1:] if s.strip()]
        require(len(rows) == 7, f'Incomplete output in {path}')
        for i, (it, t, value) in enumerate(rows):
            require(int(it) == i and abs(float(t) - i * 0.05) < 1e-12
                    and math.isfinite(float(value)), f'Invalid row {i} in {path}')
        return [float(row[2]) for row in rows]

    mass = series('dens_integral')
    require(min(mass) > 0, 'Nonpositive mass')
    require(max(series('ymu_max')) < 0.035, 'Runaway Ymu')
    ye, ymu = (0.0660246551, 0.0299529089) if z4 else (0.0660257314, 0.0299532388)
    if split2:
        require(z4, 'The imex_split2 reference uses Z4/WENOZ')
        ye, ymu = 0.0660272864, 0.0299486769
    for family, species, expected in [('ye', 1, ye), ('ymu', 3, ymu)]:
        matter = series(family + '_star_integral')
        nu = series(f'Nrad{species}_integral')
        anti = series(f'Nrad{species + 1}_integral')
        total = [a + b - c for a, b, c in zip(matter, nu, anti)]
        drift = max(abs(x - total[0]) for x in total) / mass[0]
        mean = matter[-1] / mass[-1]
        print(f'{family} final mean {mean:.10g}, peak family drift {drift:.4g}')
        require(drift < 1e-9, f'Excessive {family} drift')
        require(abs(mean - expected) < 1e-6, f'Changed {family} in reference configuration')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--z4', action='store_true', help='use Z4/WENOZ reference means')
    parser.add_argument('--split2', action='store_true', help='check the imex_split2 reference')
    args = parser.parse_args()
    check(args.folder, args.z4, args.split2)
