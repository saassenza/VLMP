#!/usr/bin/env python3
"""Compare radii of gyration: VLMP/UAMMD-structured vs the official CALVADOS package (and experiment).

    python analyse_rg.py --ref REF_DIR [--uammd UAMMD_DIR] [--equil-ns 20] [--out rg_results.md]

REF_DIR   output of calvados_rg.py (<protein>_C<v>.rg: time/ns, Rg_mass/nm, Rg_unweighted/nm)
UAMMD_DIR output of make_vlmp_rg.py after the runs (index.txt, simulationSets/.../<protein>_C<v>/rg.dat,
          traj.lammpstrj)
Rg_mass: mass-weighted (CALVADOS MW, +2 Da N-terminus, +16 Da C-terminus), the definition of the CALVADOS papers;
from the UAMMD trajectory (every 100 ps). Rg_unweighted: UAMMD GyrationRadius (every 10 ps) vs the same
quantity from the reference runs. Mean over frames after equil-ns; error = standard error from block averaging
(plateau of the Flyvbjerg-Petersen blocking curve). z = (UAMMD - CALVADOS) / sqrt(err_UAMMD^2 + err_CALVADOS^2).
Second table: mass-weighted Rg of our reference runs and of UAMMD vs the CALVADOS authors' own simulations
(published_rg.csv, made by published_rg.py); rows with different conditions (column note) are shown but not
counted in the z statistics. Without --uammd only the reference runs are analysed.
If the job scripts wrote <set folder>/node.txt (node, GPU), the node is shown per simulation and the z statistics
are also given per node (to spot a faulty node or GPU).
"""
import argparse, os, sys, glob, csv
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from proteins import PROTEINS

MW = {'A': 71.07, 'R': 156.19, 'N': 114.1, 'D': 115.09, 'C': 103.14, 'Q': 128.13, 'E': 129.11, 'G': 57.05,
      'H': 137.14, 'I': 113.16, 'L': 113.16, 'K': 128.17, 'M': 131.2, 'F': 147.18, 'P': 97.12, 'S': 87.08,
      'T': 101.11, 'W': 186.22, 'Y': 163.18, 'V': 99.13}


def block_sem(x):
    """Standard error of the mean of a correlated series (blocking, maximum over the reliable levels)."""
    x = np.asarray(x, float)
    sems = []
    while len(x) >= 32:
        sems.append(np.std(x, ddof=1) / np.sqrt(len(x)))
        x = 0.5 * (x[:len(x) // 2 * 2:2] + x[1:len(x) // 2 * 2:2])
    return max(sems) if sems else np.nan


def read_lammpstrj(f, masses, interval):
    """Mass-weighted Rg (nm) of every frame of a UAMMD lammpstrj file (positions in A; columns id, type name,
    x/xu, y/yu, z/zu) and its step, = frame index * interval (UAMMD writes the simulation time, in internal
    units and 6 significant digits, as TIMESTEP, so it is not used; the first frame is step 0)."""
    steps, rgs = [], []
    k = 0
    with open(f) as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            if line.startswith('ITEM: NUMBER OF ATOMS'):
                n = int(fh.readline())
            elif line.startswith('ITEM: ATOMS'):
                cols = line.split()[2:]
                ic = [cols.index(c) if c in cols else cols.index(c + 'u') for c in ('x', 'y', 'z')]
                iid = cols.index('id')
                rows = [fh.readline().split() for _ in range(n)]
                if len(rows[-1]) < len(cols):
                    break                                              # truncated last frame
                ids = np.array([int(r[iid]) for r in rows])
                x = np.array([[float(r[c]) for c in ic] for r in rows])[np.argsort(ids)] / 10.0
                cm = (masses[:, None] * x).sum(0) / masses.sum()
                rgs.append(np.sqrt((masses * ((x - cm) ** 2).sum(1)).sum() / masses.sum()))
                steps.append(k * interval)
                k += 1
    return np.array(steps), np.array(rgs)


def read_published(f):
    """{(protein, version): [(source, engine, Rg, err, note), ...]} from published_rg.csv."""
    pub = {}
    if os.path.exists(f):
        for r in csv.DictReader(line for line in open(f) if not line.startswith('#')):
            pub.setdefault((r['protein'], int(r['version'])), []).append(
                (r['source'], r['engine'], float(r['Rg']), float(r['Rg_err']), r['note']))
    return pub


def zstats(zs):
    zs = np.array(zs)
    if not len(zs):
        return 'no data'
    return (f'{len(zs)} comparisons: mean z {zs.mean():+.2f}, rms z {np.sqrt((zs ** 2).mean()):.2f}, '
            f'max |z| {np.abs(zs).max():.1f} (expected for agreement: mean ~0, rms ~1)')


def fmt(x, e, nd=3):
    return f'{x:.{nd}f} ± {e:.{nd + 1}f}' if np.isfinite(x) else '–'


def fz(z):
    return f'{z:+.1f}' if np.isfinite(z) else '–'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True); ap.add_argument('--uammd')
    ap.add_argument('--equil-ns', type=float, default=20.0); ap.add_argument('--dt-ps', type=float, default=0.01)
    ap.add_argument('--traj-interval', type=int, default=10000, help='steps between trajectory frames')
    ap.add_argument('--published', default=os.path.join(here, 'published_rg.csv'))
    ap.add_argument('--out', default='rg_results.md')
    a = ap.parse_args()
    sets = {}
    if a.uammd:
        for line in open(os.path.join(a.uammd, 'index.txt')):
            if not line.startswith('#'):
                w = line.split()                                   # set folder, [beads,] simulations
                for name in w[1:]:
                    if not name.isdigit():
                        sets[name] = os.path.join(a.uammd, w[0], name)
    pub = read_published(a.published)
    lines = ['| protein | N | version | Rg exp | Rg_mass CALVADOS | Rg_mass UAMMD | z | Rg_unw CALVADOS | Rg_unw UAMMD | z | '
             'length ref/UAMMD (ns) | UAMMD node |', '|' + '---|' * 12]
    znode = {}
    lpub = ['| protein | version | published (source, engine) | Rg_mass published | Rg_mass CALVADOS (ours) | z | '
            'Rg_mass UAMMD | z |', '|' + '---|' * 8]
    zs, zref, zuam = [], [], []
    for v in (1, 2, 3):
        for key, p in PROTEINS.items():
            name = f'{key}_C{v}'
            fref = os.path.join(a.ref, name + '.rg')
            rm = rme = ru = rue = np.nan; tr = 0.0
            if os.path.exists(fref):
                r = np.loadtxt(fref)
                if r.ndim == 2 and len(r) >= 64:
                    r = r[r[:, 0] > 0]                                 # reference file starts after equilibration
                    rm, rme = r[:, 1].mean(), block_sem(r[:, 1])
                    ru, rue = r[:, 2].mean(), block_sem(r[:, 2])
                    tr = r[-1, 0] - r[0, 0]
            um = ume = uu = uue = np.nan; tu = 0.0; node = '–'
            if name in sets:
                fn = os.path.join(os.path.dirname(sets[name]), 'node.txt')
                if os.path.exists(fn):
                    node = ' '.join(open(fn).read().split()[:2])
                frg = os.path.join(sets[name], 'rg.dat')
                ftr = os.path.join(sets[name], 'traj.lammpstrj')
                if os.path.exists(frg):
                    g = np.loadtxt(frg, comments='#')
                    if g.ndim == 2:
                        g = g[g[:, 0] * a.dt_ps / 1000 > a.equil_ns]
                        if len(g) >= 64:
                            uu, uue = g[:, 1].mean() / 10, block_sem(g[:, 1] / 10)
                            tu = (g[-1, 0] - g[0, 0]) * a.dt_ps / 1000
                if os.path.exists(ftr):
                    m = np.array([MW[c] for c in p['fasta']]); m[0] += 2; m[-1] += 16
                    st, rg = read_lammpstrj(ftr, m, a.traj_interval)
                    rg = rg[st * a.dt_ps / 1000 > a.equil_ns]
                    if len(rg) >= 64:
                        um, ume = rg.mean(), block_sem(rg)
            if not (np.isfinite(rm) or np.isfinite(um)):
                continue
            z1 = (um - rm) / np.hypot(ume, rme); z2 = (uu - ru) / np.hypot(uue, rue)
            zs += [z for z in (z1, z2) if np.isfinite(z)]
            znode.setdefault(node.split()[0], []).extend(z for z in (z1, z2) if np.isfinite(z))
            lines.append(f'| {p["label"]} | {len(p["fasta"])} | C{v} | {p["expRg"]:.2f} ± {p["expRgErr"]:.2f} | '
                         f'{fmt(rm, rme)} | {fmt(um, ume)} | {fz(z1)} | {fmt(ru, rue)} | '
                         f'{fmt(uu, uue)} | {fz(z2)} | {tr:.0f} / {tu:.0f} | {node} |')
            for src, eng, pm, pe, note in pub.get((key, v), []):
                zr = (rm - pm) / np.hypot(rme, pe); zu = (um - pm) / np.hypot(ume, pe)
                if not note:
                    zref += [zr] if np.isfinite(zr) else []; zuam += [zu] if np.isfinite(zu) else []
                lpub.append(f'| {p["label"]} | C{v} | {src}, {eng}{" (*" + note + ")" if note else ""} | '
                            f'{fmt(pm, pe)} | {fmt(rm, rme)} | {fz(zr)} | {fmt(um, ume)} | {fz(zu)} |')
    pernode = ''.join(f'\n- {n}: ' + zstats(z) for n, z in sorted(znode.items()) if n != '–' and len(z))
    txt = ('## UAMMD-structured vs the official package (our runs)\n\n' + '\n'.join(lines) + '\n\n' + zstats(zs) +
           ('\n\nPer node:' + pernode if pernode else '') +
           '\n\n## Comparison with the CALVADOS authors\' simulations\n\n' + '\n'.join(lpub) + '\n\n' +
           'CALVADOS (ours) vs published: ' + zstats(zref) + '\n\nUAMMD vs published: ' + zstats(zuam) +
           '\n\n(*) different conditions: not counted in the z statistics.\n')
    open(a.out, 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
