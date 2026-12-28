#!/usr/bin/env python3
"""Test of the bead selection of the MADna model (MADna._processSelection).

    PYTHONPATH=<VLMP repo> python test_selection.py        # exit status 0 = all passed

The topology is built with ~90 selections per base pair. Since 2026-12-28 a selection of a single base pair only
checks the beads of that base pair (before: all the beads, i.e. quadratic cost, 47 s for 1000 bp). Checked here:
  1. same result, in the same order, as the original implementation (reference() below) for all combinations of
     base pair, bead type, strand and base-pair type, also for several base pairs and for particle ids;
  2. the time to build the model grows about linearly with the length (1000 vs 250 bp: well below the factor 16
     of a quadratic cost).
Note: without basePairIndex the last base pair is not selected (known bug, kept as it was; e.g. 'dna type B').
"""
import sys, time, random, logging, itertools
import VLMP
from VLMP.components.models.MADna import MADna
from VLMP.components.units import KcalMol_A

logging.getLogger('VLMP').setLevel(logging.CRITICAL)


class Types:
    def addType(self, **kwargs): pass


class Ensemble:
    def getEnsembleComponent(self, name): return 300.0


def build(sequence):
    return MADna('dna', units=KcalMol_A('KcalMol_A'), types=Types(), ensemble=Ensemble(), sequence=sequence)


def reference(m, **sel):
    """Original implementation: every bead is checked."""
    sel = {k: v if type(v) is list else [v] for k, v in sel.items()}
    ids     = set(sel.get('particleId', range(m.nAtoms)))
    types   = set(sel.get('type', 'SPACGT'))
    if 'B' in types: types = (types - {'B'}) | set('ACGT')
    strands = set(sel.get('strand', [1, 2]))
    bps     = set(b if b > 0 else m.seqLen + b + 1 for b in sel['basePairIndex']) if 'basePairIndex' in sel else set(range(m.seqLen))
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
