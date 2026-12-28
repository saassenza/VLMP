#!/usr/bin/env python3
"""Test of VLMP.utils.neighbourList.checkCellListBox (size of the box against the largest cutoff).

    PYTHONPATH=<VLMP repo> python test_cell_list_box.py        # exit status 0 = all passed

A box smaller than twice the largest cutoff is refused. A box with fewer than 3 cells of cutOffVerletFactor x cutoff in
a dimension is accepted with a warning: it is right with UAMMD-structured a8ebd3f (28/12/2026) or later, while earlier
versions count pairs several times (found with the CALVADOS Rg test, 2026-11-21: Hst5, box 127.4 A, cutoff
40 A x 1.1 = 44 A). Checked here:
  1. full VLMP run: Calvados Hst5 (C1, C2, C3; largest cutoff 40 A: refused below 80 A, warning below 132 A) and
     MADna (largest cutoff 4 Debye lengths = 31.4 A, Verlet factor 1.5: refused below 62.8 A, warning below 141.4 A);
  2. the helper on hand-made force fields: cutOffFactor x largest sigma or Debye length, several cutoff parameters
     (cutOffNP/cutOffDH and their factors), default Verlet factor 1.1, no neighbour list -> not checked.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, tempfile, logging
sys.path.insert(0, '')                               # VLMP imports ./working_VLMP
import VLMP
from VLMP.utils.units import picosecond2KcalMol_A_time
from VLMP.utils.neighbourList import checkCellListBox

logging.getLogger('VLMP').setLevel(logging.CRITICAL)
from VLMP.utils import neighbourList
warnings = []


class Recorder:                                      # logger of the check: keeps the warnings
    def warning(self, m): warnings.append(m)
    def error(self, m): pass
    def debug(self, m): pass


class FakeLogging:
    @staticmethod
    def getLogger(name): return Recorder()


neighbourList.logging = FakeLogging
HST5 = 'DSHAKRHHGYKRKFHEKHHSHRGY'
ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def outcome(call):
    """'refused', 'warning' or 'accepted'"""
    warnings.clear()
    try:
        call()
    except ValueError as e:
        if 'checkCellListBox' not in str(e):
            raise
        return 'refused'
    return 'warning' if warnings else 'accepted'


def vlmp(L, name, model):
    ps = picosecond2KcalMol_A_time()
    pool = [{'system': [{'type': 'simulationName', 'parameters': {'simulationName': f'{name}_{L}'}}],
             'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
             'ensemble': [{'type': 'NVT', 'parameters': {'box': [L, L, L], 'temperature': 300.0}}],
             'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.01 * ps, 'frictionConstant': 0.01 / ps,
                                                            'integrationSteps': 100}}],
             'models': [model]}]
    return outcome(lambda: VLMP.VLMP('working_VLMP').loadSimulationPool(pool))


os.chdir(tempfile.mkdtemp(prefix='vlmp_cellbox_'))  # VLMP writes ./working_VLMP


print('1. VLMP')
for v in (1, 2, 3):
    model = {'type': 'Calvados', 'parameters': {'sequence': HST5, 'version': v, 'ionicStrength': 150.0, 'pH': 7.5}}
    for L, expect in ((79.9, 'refused'), (80.1, 'warning'), (127.4, 'warning'), (131.9, 'warning'),
                      (132.1, 'accepted'), (150.0, 'accepted')):
        check(f'Calvados {v}, box {L} A: {expect}', vlmp(L, f'hst5_{v}', model) == expect)
model = {'type': 'MADna', 'parameters': {'sequence': 'CAAGATGCGTAC', 'ionicStrength': 150.0}}
for L, expect in ((62.7, 'refused'), (63.0, 'warning'), (141.0, 'warning'), (141.8, 'accepted')):
    check(f'MADna, box {L} A: {expect}', vlmp(L, 'madna', model) == expect)


def ff(box, entries):
    return {'global': {'ensemble': {'labels': ['box', 'temperature'], 'data': [[box, 300.0]]}},
            'topology': {'forceField': entries}}


def helper(box, entries):
    return outcome(lambda: checkCellListBox(ff(box, entries), 'test'))


print('2. helper on hand-made force fields')
nl = {'type': ['VerletConditionalListSet', 'nonExcluded'], 'parameters': {'cutOffVerletFactor': 1.5}}
lj = {'type': ['NonBonded', 'LennardJonesType1'], 'parameters': {'cutOffFactor': 2.5, 'condition': 'nonExcluded'},
      'labels': ['name_i', 'name_j', 'epsilon', 'sigma'], 'data': [['A', 'A', 1.0, 1.0], ['A', 'B', 1.0, 2.0]]}
# cutoff 2.5 x 2.0 = 5: refused below 10; cell 7.5: warning below 22.5. Only one small dimension is enough
for L, expect in ((9.9, 'refused'), (10.1, 'warning'), (22.4, 'warning'), (22.6, 'accepted')):
    check(f'cutOffFactor x max sigma: box {L}: {expect}', helper([30, L, 30], {'nl': nl, 'lj': lj}) == expect)
# largest cutoff 20, default Verlet factor 1.1: refused below 40, warning below 66
nl0 = {'type': ['VerletConditionalListSet', 'nonExcluded'], 'parameters': {}}
kh = {'type': ['NonBonded', 'KimHummer'], 'parameters': {'cutOffNP': 10.0, 'cutOffDH': 20.0}}
khF = {'type': ['NonBonded', 'KimHummer'], 'parameters': {'cutOffNPFactor': 2.5, 'cutOffDHFactor': 2.0, 'debyeLength': 10.0},
       'labels': ['name_i', 'name_j', 'epsilon', 'sigma'], 'data': [['A', 'A', 1.0, 4.0]]}
dh = {'type': ['NonBonded', 'DebyeHuckel'], 'parameters': {'cutOffFactor': 2.0, 'debyeLength': 10.0}}
for name, entry in (('cutOffNP/cutOffDH', kh), ('cutOffNPFactor/cutOffDHFactor', khF), ('cutOffFactor x Debye length', dh)):
    for L, expect in ((39.9, 'refused'), (40.1, 'warning'), (65.9, 'warning'), (66.1, 'accepted')):
        check(f'{name}: box {L}: {expect}', helper([L, L, L], {'nl': nl0, 'x': entry}) == expect)
check('number of cells returned', checkCellListBox(ff([100, 67, 100], {'nl': nl0, 'kh': kh})) == 3)
check('no neighbour list: not checked', checkCellListBox(ff([1, 1, 1], {'kh': kh})) is None)

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
