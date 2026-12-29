#!/usr/bin/env python3
"""Test of the expressions that combine selections (VLMP/utils/selections): and, or, not, parentheses.

    PYTHONPATH=<VLMP repo> python test_selections.py        # exit status 0 = all passed

Until 2026-12-29 a model named several times in an expression always got its first selection: 'dna res 1 or dna res 12' selected
only the residue 1. Each expression is compared here with sets of ids computed from the structure of the models. Two copies of the
same molecule, so that the selections also need the offset of the ids of the second one.
"""
import sys, logging
import VLMP
from VLMP.components.models.MADna import MADna
from VLMP.components.units import KcalMol_A
from VLMP.utils.selections import processSelections

logging.getLogger('VLMP').setLevel(logging.CRITICAL)


class Types:
    def addType(self, **kwargs): pass


class Ensemble:
    def getEnsembleComponent(self, name): return 300.0


models = [MADna(name, units=KcalMol_A('KcalMol_A'), types=Types(), ensemble=Ensemble(), sequence='CAAGATGCGTAC') for name in ('a', 'b')]
N = models[0].getNumberOfParticles()
for k, m in enumerate(models): m.setIdOffset(k*N)


def sel(name, column=None, *values):
    k = 'ab'.index(name)
    rows = models[k].getStructure()['data']   # id, type, resId, chainId
    return {r[0]+k*N for r in rows if column is None or r[{'type': 1, 'res': 2, 'chain': 3}[column]] in values}


A, B = sel('a'), sel('b')
cases = {'a res 1 or a res 12':                       sel('a', 'res', 1, 12),
         'a res 12 or a res 1':                       sel('a', 'res', 1, 12),
         'a res 3 and a chain 1':                     sel('a', 'res', 3) & sel('a', 'chain', 1),
         'a chain 1 and a res 3':                     sel('a', 'res', 3) & sel('a', 'chain', 1),
         'a strand 1 and a basePairIndex 3 4 5':      sel('a', 'res', 3, 4, 5) & sel('a', 'chain', 1),
         'a basePairIndex 3 4 5 and a type P':        sel('a', 'res', 3, 4, 5) & sel('a', 'type', 'P'),
         'b res 2:4 and b not chain 2':               sel('b', 'res', 2, 3, 4) & sel('b', 'chain', 1),
         'a res 1 or b res 1':                        sel('a', 'res', 1) | sel('b', 'res', 1),
         'a or b':                                    A | B,
         'a or b res 2':                              A | sel('b', 'res', 2),
         'b res 2 or a':                              A | sel('b', 'res', 2),
         'all and b res 2':                           sel('b', 'res', 2),
         'a and a res 2':                             sel('a', 'res', 2),
         'not a':                                     B,
         '(a res 1 or a res 2) and a chain 2':        sel('a', 'res', 1, 2) & sel('a', 'chain', 2),
         '(a res 1 or a res 2) or (b res 3 or b res 4)': sel('a', 'res', 1, 2) | sel('b', 'res', 3, 4),
         '(a res 1 and a chain 1) or (b res 1 and b chain 1)': (sel('a', 'res', 1) | sel('b', 'res', 1)) & (sel('a', 'chain', 1) | sel('b', 'chain', 1))}

ok = True
for expression, expected in cases.items():
    try:
        good = expected and set(processSelections(models, {'s': expression})['s']) == expected
    except Exception as e:
        good = False
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {expression}: {len(expected)} beads')
print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
