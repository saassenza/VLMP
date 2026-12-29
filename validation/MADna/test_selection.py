#!/usr/bin/env python3
"""Test of the bead selection of the MADna model (MADna._processSelection).

    PYTHONPATH=<VLMP repo> python test_selection.py        # exit status 0 = all passed

The topology is built with ~90 selections per base pair. Since 2026-12-28 a selection of a single base pair only
checks the beads of that base pair (before: all the beads, i.e. quadratic cost, 47 s for 1000 bp). Checked here:
  1. same result as a check of every bead (reference() below) for all combinations of
     base pair, bead type, strand and base-pair type, also for several base pairs and for particle ids;
  2. the time to build the model grows about linearly with the length (1000 vs 250 bp: well below the factor 16
     of a quadratic cost).
  3. the selections as written by the user ('dna strand 1', 'dna not type P', ...) against the position of each bead in the
     molecule: strand 1 = ids 0 to 3n-2 (S B P S B P ... S B), strand 2 = the others, in the same order from its 5' end;
  4. wrong values stop with an error.
Until 2026-12-29 the last base pair was not selected without basePairIndex (e.g. 'dna type B', 'dna strand 1').
"""
import sys, time, random, logging, itertools
import VLMP
from VLMP.components.models.MADna import MADna
from VLMP.components.units import KcalMol_A
from VLMP.utils.selections import processSelections

logging.getLogger('VLMP').setLevel(logging.CRITICAL)


class Types:
    def addType(self, **kwargs): pass


class Ensemble:
    def getEnsembleComponent(self, name): return 300.0


def build(sequence):
    return MADna('dna', units=KcalMol_A('KcalMol_A'), types=Types(), ensemble=Ensemble(), sequence=sequence)


def reference(m, **sel):
    """Every bead is checked."""
    sel = {k: v if type(v) is list else [v] for k, v in sel.items()}
    ids     = set(sel.get('particleId', range(m.nAtoms)))
    types   = set(sel.get('type', 'SPACGT'))
    if 'B' in types: types = (types - {'B'}) | set('ACGT')
    strands = set(sel.get('strand', [1, 2]))
    bps     = set(b if b > 0 else m.seqLen + b + 1 for b in sel['basePairIndex']) if 'basePairIndex' in sel else set(range(1, m.seqLen+1))
    bpTypes = set(sel.get('basePairType', 'ACGT'))
    return list(set([b['index'] for b in m.structure.values() if b['index'] in ids and b['type'] in types and
                     b['strand'] in strands and b['basePairIndex'] in bps and b['basePairType'] in bpTypes]))


random.seed(1)
ok = True
nChecks = 0
for n in (2, 3, 12, 60):
    m = build(''.join(random.choice('ACGT') for _ in range(n)))
    options = {'basePairIndex': [None] + list(range(1, n+1)) + [-1, [1, n], [n, 1, 2], list(range(1, n+1))],
               'type':          [None, 'S', 'P', 'B', 'A', ['S', 'C'], ['S', 'P', 'B']],
               'strand':        [None, 1, 2, [1, 2]],
               'basePairType':  [None, 'G', ['A', 'T']],
               'particleId':    [None, [0, 3, 5, 6*n-3]]}
    for values in itertools.product(*options.values()):
        sel = {k: v for k, v in zip(options, values) if v is not None}
        nChecks += 1
        if m._processSelection(**sel) != reference(m, **sel):
            ok = False
            print(f'  [FAIL] {n} bp, {sel}')
print(f'  [{"OK" if ok else "FAIL"}] {nChecks} selections equal to the reference')

print('selections as written by the user')
n = 10
sequence = 'CAAGATGCGT'
pair = dict(zip('ACGT', 'TGCA'))
m = build(sequence); m.setIdOffset(0)
beads = {}   # id -> type, strand, base pair: from the layout of the molecule only
for i in range(3*n-1):
    k, kind = i//3, 'SBP'[i % 3]
    beads[i]       = ('P', 1, k+2) if kind == 'P' else ('S' if kind == 'S' else sequence[k], 1, k+1)
    beads[3*n-1+i] = ('P', 2, n-k-1) if kind == 'P' else ('S' if kind == 'S' else pair[sequence[n-1-k]], 2, n-k)
cases = {'dna':                        lambda t, s, b: True,
         'dna strand 1':               lambda t, s, b: s == 1,
         'dna strand 2':               lambda t, s, b: s == 2,
         'dna strand 1 2':             lambda t, s, b: True,
         'dna not strand 1':           lambda t, s, b: s == 2,
         'dna type P':                 lambda t, s, b: t == 'P',
         'dna type S':                 lambda t, s, b: t == 'S',
         'dna type B':                 lambda t, s, b: t in 'ACGT',
         'dna type A':                 lambda t, s, b: t == 'A',
         'dna type P G T':             lambda t, s, b: t in 'PGT',
         'dna not type B':             lambda t, s, b: t in 'SP',
         'dna basePairType G':         lambda t, s, b: sequence[b-1] == 'G',
         'dna basePairType A T':       lambda t, s, b: sequence[b-1] in 'AT',
         'dna basePairIndex 1 10':     lambda t, s, b: b in (1, 10),
         'dna basePairIndex -1 -10':   lambda t, s, b: b in (1, 10),
         'dna strand 1 and dna basePairIndex -1': lambda t, s, b: s == 1 and b == 10,
         'dna basePairIndex 10 and dna type B':   lambda t, s, b: b == 10 and t in 'ACGT'}
for expression, f in cases.items():
    good = sorted(processSelections([m], {'s': expression})['s']) == [i for i in sorted(beads) if f(*beads[i])]
    ok &= good
    print(f'  [{"OK" if good else "FAIL"}] {expression}')
last = f'dna particleId {3*n-4} {3*n-3} {3*n-2} {3*n-1}'
good = sorted(processSelections([m], {'s': last})['s']) == list(range(3*n-4, 3*n))
ok &= good
print(f'  [{"OK" if good else "FAIL"}] {last}')
for expression in ('dna type X', 'dna strand 3', 'dna basePairType P', 'dna basePairIndex 0', 'dna basePairIndex 11', 'dna basePairIndex -11'):
    try:
        processSelections([m], {'s': expression}); good = False
    except Exception:
        good = True
    ok &= good
    print(f'  [{"OK" if good else "FAIL"}] error: {expression}')

times = []
for n in (250, 1000):
    sequence = ''.join(random.choice('ACGT') for _ in range(n))
    t = time.perf_counter()
    build(sequence)
    times.append(time.perf_counter() - t)
linear = times[1] < 8*times[0]
ok &= linear
print(f'  [{"OK" if linear else "FAIL"}] building time: {times[0]:.2f} s (250 bp), {times[1]:.2f} s (1000 bp)')

sys.exit(0 if ok else 1)
