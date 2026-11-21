#!/usr/bin/env python3
"""Radii of gyration from the CALVADOS authors' own simulations -> published_rg.csv.

    python -I published_rg.py [--dl DOWNLOAD_DIR] [--out published_rg.csv]

Downloads (if not already in DOWNLOAD_DIR) the per-protein Rg time series of the proteins in proteins.py and
writes mean and block-averaged standard error (same estimator as analyse_rg.py). Sources, all with the Rg
definition of analyse_rg.py (mass-weighted, +2 Da N-terminus, +16 Da C-terminus, mean over frames):
  C1  github.com/KULL-Centre/papers 2022/CG-cutoffs-Tesei-et-al/SC/M1_40/1_init_proteinsRgs.pkl
      (Tesei & Lindorff-Larsen 2022; HOOMD-blue, Ashbaugh-Hatch cutoff 4.0 nm; data CC-BY-4.0, Zenodo 7437501)
  C2  same folder, SC/05_24_20 (lambdas_0 = CALVADOS 2, cutoff 2.0 nm)
  C2  github.com/KULL-Centre/_2024_Cao_CALVADOSCOM data/CALVADOS2CA_2.0_0.05_1_validate/<protein>/0/Rg_traj.npy
      (Cao et al. 2024; OpenMM, cutoff 2.0 nm; MIT licence)
  C3  same repository, data/IDPs_MDPsCOM_2.2_0.08_2_validate/<protein>/3/Rg_traj.npy (cutoff 2.0 nm)
The "1_init" simulations of the 2022 optimisation used the lambdas_0 column of the residues.csv of the same
folder (optimize.py writes the optimised lambdas only afterwards); M1_40 lambdas_0 = CALVADOS 1,
05_24_20 lambdas_0 = CALVADOS 2. Conditions (T, ionic strength, pH) and sequences are checked against
proteins.py; mismatches go into the column `note` (analyse_rg.py does not use those rows for z statistics).

The .pkl files are pandas pickles: they are NOT unpickled (that could run code). An inert unpickler maps every
class to a placeholder that only records its arguments, and the arrays are rebuilt from the raw bytes.
"""
import argparse, os, sys, pickle, urllib.request
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from proteins import PROTEINS
from analyse_rg import block_sem

PAPERS = 'https://raw.githubusercontent.com/KULL-Centre/papers/HEAD/2022/CG-cutoffs-Tesei-et-al/SC'
CAO = 'https://raw.githubusercontent.com/KULL-Centre/_2024_Cao_CALVADOSCOM/HEAD/data'
SETS_2022 = [(1, 'M1_40'), (2, '05_24_20')]
SETS_2024 = [(2, 'CALVADOS2CA_2.0_0.05_1_validate', 0), (3, 'IDPs_MDPsCOM_2.2_0.08_2_validate', 3)]
NAME_2024 = {'A1S50': 'A1S@S50'}


# ---- inert reading of pandas pickles -------------------------------------------------------------------------
class Stub:
    """Placeholder for any class/function in the pickle: stores arguments and state, executes nothing."""
    def __new__(cls, *a, **k):
        o = object.__new__(cls); o.args, o.state = a, None; return o
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.state = s
    def __call__(self, *a, **k):
        o = Stub(*a); o.func = self; return o
    def __setitem__(self, k, v): pass
    def append(self, v): pass
    def extend(self, v): pass
    @classmethod
    def kind(cls): return cls.__name__


class InertUnpickler(pickle._Unpickler):
    _types = {}
    def find_class(self, mod, name):
        k = f'{mod}.{name}'
        return self._types.setdefault(k, type(k, (Stub,), {}))


def ndarray(x):
    """numpy array from the placeholder of numpy _frombuffer (args) or _reconstruct (state)."""
    if x.kind().endswith('_frombuffer'):
        b, dt, shape, order = x.args
        return np.frombuffer(bytes(b), dtype=np.dtype(dt.args[0])).reshape(shape, order=order)
    _, shape, dt, _, data = x.state
    if isinstance(data, list):
        return np.array(data, dtype=object).reshape(shape)
    return np.frombuffer(bytes(data), dtype=np.dtype(dt.args[0])).reshape(shape)


def dataframe(f):
    """{column: {row: value}} of a pickled pandas DataFrame (old and new block formats)."""
    with open(f, 'rb') as fh:
        df = InertUnpickler(fh).load()
    blocks, axes = df.state['_mgr'].args
    index = lambda a: list(ndarray(a.args[1]['data']).ravel())
    cols, rows = index(axes[0]), index(axes[1])
    out = {}
    for b in blocks:
        values, placement = ndarray(b.args[0]), b.args[1]
        pos = range(*placement.args) if placement.kind().endswith('slice') else ndarray(placement).ravel()
        for i, c in enumerate(pos):
            out[cols[c]] = dict(zip(rows, values[i]))
    return out


# ---- main ------------------------------------------------------------------------------------------------------
def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f'not available: {url} ({e})')
            return None
    return path


def check(p, T, I, pH, seq):
    bad = [f'{n} {x:g} (here {y:g})' for n, x, y in (('T', T, p['temp']), ('I', I, p['ionic']), ('pH', pH, p['pH']))
           if abs(float(x) - float(y)) > 1e-6]
    if seq != p['fasta']:
        bad.append('different sequence')
    return '; '.join(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dl', default='published_downloads'); ap.add_argument('--out', default='published_rg.csv')
    a = ap.parse_args()
    rows = []
    for v, d in SETS_2022:
        f = fetch(f'{PAPERS}/{d}/1_init_proteinsRgs.pkl', os.path.join(a.dl, 'papers2022', d, '1_init_proteinsRgs.pkl'))
        df = dataframe(f)
        for key, p in PROTEINS.items():
            if key not in df['rgarray']:
                continue
            rg = ndarray(df['rgarray'][key])
            note = check(p, df['temp'][key], df['ionic'][key], df['pH'][key], ''.join(df['fasta'][key]))
            rows.append((key, v, f'Tesei2022 SC/{d}', 'HOOMD-blue', rg.mean(), block_sem(rg), len(rg), note))
    for v, d, cyc in SETS_2024:
        f = fetch(f'{CAO}/{d}/IDPsRgs_validate.pkl', os.path.join(a.dl, 'cao2024', d, 'IDPsRgs_validate.pkl'))
        df = dataframe(f)
        for key, p in PROTEINS.items():
            name = NAME_2024.get(key, key)
            if name not in df['temp']:
                continue
            f = fetch(f'{CAO}/{d}/{name}/{cyc}/Rg_traj.npy', os.path.join(a.dl, 'cao2024', d, name, str(cyc), 'Rg_traj.npy'))
            if f is None:
                continue
            rg = np.load(f, allow_pickle=False)
            fasta = df['fasta'][name]; fasta = ''.join(fasta) if isinstance(fasta, list) else fasta
            note = check(p, df['temp'][name], df['ionic'][name], df['pH'][name], fasta)
            rows.append((key, v, f'Cao2024 {d}', 'OpenMM', rg.mean(), block_sem(rg), len(rg), note))
    with open(a.out, 'w') as fo:
        fo.write('# Rg (nm) from the CALVADOS authors\' simulations; written by published_rg.py (sources in its docstring)\n')
        fo.write('protein,version,source,engine,Rg,Rg_err,frames,note\n')
        for r in rows:
            fo.write(f'{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.4f},{r[5]:.4f},{r[6]},{r[7]}\n')
    print(open(a.out).read())


if __name__ == '__main__':
    main()
