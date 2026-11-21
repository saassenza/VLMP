#!/usr/bin/env python3
"""Test cases for the check of VLMP's Calvados model against the official CALVADOS package.

    python3 cases.py        # writes cases/<name>/eval_positions.dat (+ VLMP input files)

Units: Angstrom, K, mM. Two kinds of case:
  idp     two chains of the same random sequence (charged residues, His at pH 6.5), conformations
          = random walks (bond 3.7-3.9 A, no pair closer than 5.0 A), one chain across the periodic
          boundary, the other in contact with it
  folded  (optional, see CALVADOS_FIBRIL_DATA) the RIPK fibril (65 chains x 88 residues, COM beads), domains =
          cores 33-56 (one domain with all cores, or two domains), evaluated at the minimised start
          structure plus Gaussian noise (0.3 A) so that bonds and elastic network are not at rest
"""
import os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(here, '..', 'data')
RESIDUES = {v: os.path.join(DATA, f'residues_CALVADOS{v}.csv') for v in (1, 2, 3)}   # authors' tables (data/README)
# Optional large multidomain test (RIPK fibril, 65 chains x 88 residues; not distributed): folder with
# fibril_heavy_cgframe.pdb, sequence.txt, bonds.dat and start.dat, given in the environment variable
# CALVADOS_FIBRIL_DATA. Without it the fibril cases are skipped.
FIBRIL_DATA = os.environ.get('CALVADOS_FIBRIL_DATA', '')

# (CALVADOS 1 lambdas of VLMP's Calvados.py, kept for reference; the tests use data/residues_CALVADOS1.csv)
LAMBDA_C1 = {'ALA': 0.0011162643859539, 'ARG': 0.7249915947715210, 'ASN': 0.4383272997027280, 'ASP': 0.0291821237763497,
             'CYS': 0.610362354303913, 'GLN': 0.3268188050525210, 'GLU': 0.0061002816086497, 'GLY': 0.7012713677972460,
             'HIS': 0.4651948082346980, 'ILE': 0.6075268330845270, 'LEU': 0.5563020305733200, 'LYS': 0.0586171731586979,
             'MET': 0.7458993420826710, 'PHE': 0.9216959832175940, 'PRO': 0.3729641853599350, 'SER': 0.4648570130065610,
             'THR': 0.5379777613307020, 'TRP': 0.9844235478393930, 'TYR': 0.9950108229594320, 'VAL': 0.4185006852559870}

rng = np.random.default_rng(2026)
SEQ = ''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'), 120))

NRES, CORE, NCH = 88, (33, 56), 65
ONE_DOMAIN = [[(k * NRES + CORE[0], k * NRES + CORE[1]) for k in range(NCH)]]
TWO_DOMAINS = [[(k * NRES + CORE[0], k * NRES + CORE[1]) for k in range(0, 32)],
               [(k * NRES + CORE[0], k * NRES + CORE[1]) for k in range(32, NCH)]]

idp = dict(kind='idp', seq=SEQ, nmol=2, box=[300., 300., 300.], T=298.0, I=150.0, pH=6.5)
HAVE_FIBRIL = bool(FIBRIL_DATA) and os.path.exists(os.path.join(FIBRIL_DATA, 'sequence.txt'))
fib = dict(kind='folded', pdb=os.path.join(FIBRIL_DATA, 'fibril_heavy_cgframe.pdb'),
           seq=open(os.path.join(FIBRIL_DATA, 'sequence.txt')).read().strip() if HAVE_FIBRIL else '',
           bonds=os.path.join(FIBRIL_DATA, 'bonds.dat'), box=[1200., 1200., 1200.], T=293.15, I=150.0, pH=7.5)

# phosphorylated IDP: B = pSer, O = pThr (pCALVADOS2)
PSEQ = SEQ[:20] + 'BOB' + SEQ[23:60] + 'OBO' + SEQ[63:]
PHOSPHO = {'SEP': dict(one='B', lam=0.0925, sig=0.601, MW=165.04, pKa=6.01),
           'TPO': dict(one='O', lam=0.0013, sig=0.635, MW=179.07, pKa=6.3)}

# AlphaFold model of lysozyme (CALVADOS repository, examples/single_AF_CALVADOS), Go restraints
AFDIR = os.path.join(DATA, 'AF-P00698')
af = dict(kind='go', pdb=os.path.join(AFDIR, 'AF-P00698.pdb'), pae=os.path.join(AFDIR, 'AF-P00698.json'),
          box=[200., 200., 200.], T=293.15, I=150.0, pH=7.5, version=3, rc_lj=20.0)

CASES = [
    dict(idp, name='idp_c3', version=3, rc_lj=20.0),
    dict(idp, name='idp_c2', version=2, rc_lj=20.0),
    dict(idp, name='idp_c1', version=1, rc_lj=40.0),
    dict(idp, name='idp_c3_Nterm_310K_50mM', version=3, rc_lj=20.0, T=310.0, I=50.0, pH=7.0, charge_termini='N'),
    dict(fib, name='fibril_c3', version=3, rc_lj=20.0, domains_1based=ONE_DOMAIN),
    dict(fib, name='fibril_c3_2domains', version=3, rc_lj=20.0, domains_1based=TWO_DOMAINS),
    dict(idp, name='phospho_c2', seq=PSEQ, version=2, rc_lj=20.0),
    dict(idp, name='phospho_c3', seq=PSEQ, version=3, rc_lj=20.0, pH=7.0),
    dict(af, name='af_go'),
    dict(af, name='af_go_lowconf', lowconf=(60, 80, 75.0)),   # pLDDT of residues 60-80 (1-based) set to 75: scaled pairs
]
if not HAVE_FIBRIL:
    CASES = [c for c in CASES if c['kind'] != 'folded']


def random_walk(n, start, rng, others=np.zeros((0, 3)), dmin=5.0):
    X = [np.asarray(start, float)]
    while len(X) < n:
        for _ in range(1000):
            v = rng.normal(size=3); v /= np.linalg.norm(v)
            x = X[-1] + rng.uniform(3.7, 3.9) * v
            P = np.vstack([others] + X[:-1]) if len(X) > 1 or len(others) else np.zeros((0, 3))
            if len(P) == 0 or np.min(np.linalg.norm(P - x, axis=1)) > dmin:
                X.append(x); break
        else:
            raise RuntimeError('random walk stuck')
    return np.array(X)


if __name__ == '__main__':
    for c in CASES:
        d = os.path.join(here, 'cases', c['name']); os.makedirs(d, exist_ok=True)
        if c['kind'] == 'idp':
            r = np.random.default_rng(7)
            A = random_walk(len(c['seq']), [0., 0., 0.], r)                       # across the box corner
            B = random_walk(len(c['seq']), A.mean(0) + [12., 0., 0.], r, others=A)
            X = np.vstack([A, B])
            with open(os.path.join(d, 'bonds.dat'), 'w') as f:
                n = len(c['seq'])
                f.write(f'0-{n-1}\n{n}-{2*n-1}\n')
        elif c['kind'] == 'go':
            # pLDDT file (text) and PDB: the low-confidence variant changes the B-factors of a segment
            lines = open(c['pdb']).read().splitlines()
            if 'lowconf' in c:
                a, b, v = c['lowconf']
                lines = [l[:60] + '%6.2f' % v + l[66:] if l.startswith('ATOM') and a <= int(l[22:26]) <= b else l
                         for l in lines]
            open(os.path.join(d, 'model.pdb'), 'w').write('\n'.join(lines) + '\n')
            X = None                                    # set by ref_calvados.py (package COM beads + noise)
        else:
            X = np.loadtxt(os.path.join(FIBRIL_DATA, 'start.dat')) + 600.0
            X += np.random.default_rng(11).normal(scale=0.3, size=X.shape)   # bonds and ENM off rest
            with open(os.path.join(d, 'domains.dat'), 'w') as f:                   # VLMP: 0-based, inclusive
                for dom in c['domains_1based']:
                    f.write(' '.join(f'{a-1}-{b-1}' for a, b in dom) + '\n')
        if X is not None:
            np.savetxt(os.path.join(d, 'eval_positions.dat'), X, fmt='%.6f')
        print(c['name'], len(X) if X is not None else '(positions from ref_calvados.py)')
