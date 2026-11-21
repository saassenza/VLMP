#!/usr/bin/env python3
"""Test of VLMP.utils.neighbourList.checkCellListBox (VLMP refuses boxes too small for the UAMMD cell list).

    PYTHONPATH=<VLMP repo> python test_cell_list_box.py        # exit status 0 = all passed

UAMMD-structured builds the cell list of a VerletConditionalListSet with cells of cutOffVerletFactor x cutoff and
needs at least 3 cells per dimension; with 2 cells pairs are counted twice without any error (found with the
CALVADOS Rg test, 2026-11-21: Hst5, box 127.4 A, cutoff 40 A x 1.1 = 44 A). Checked here:
  1. full VLMP run, Calvados Hst5 (C1, C2, C3; largest cutoff 40 A, 3 cells need 132 A): box 127.4 A (the box of
     the failed run) and 131.9 A are refused, 132.1 A and 150 A are accepted;
  2. the helper on hand-made force fields: cutOffFactor x largest sigma, several cutoff parameters
     (cutOffNP/cutOffDH), default Verlet factor 1.1, no neighbour list -> not checked.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, tempfile, logging
sys.path.insert(0, '')                               # VLMP imports ./working_VLMP
import VLMP
from VLMP.utils.units import picosecond2KcalMol_A_time
from VLMP.utils.neighbourList import checkCellListBox

logging.getLogger('VLMP').setLevel(logging.CRITICAL)
HST5 = 'DSHAKRHHGYKRKFHEKHHSHRGY'
ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def vlmp_accepts(L, version):
    ps = picosecond2KcalMol_A_time()
    pool = [{'system': [{'type': 'simulationName', 'parameters': {'simulationName': f'hst5_{version}_{L}'}}],
             'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
             'ensemble': [{'type': 'NVT', 'parameters': {'box': [L, L, L], 'temperature': 293.0}}],
             'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.01 * ps, 'frictionConstant': 0.01 / ps,
                                                            'integrationSteps': 100}}],
             'models': [{'type': 'Calvados', 'parameters': {'sequence': HST5, 'version': version,
                                                            'ionicStrength': 150.0, 'pH': 7.5}}]}]
    try:
        VLMP.VLMP('working_VLMP').loadSimulationPool(pool)
        return True
    except ValueError as e:
        if 'checkCellListBox' not in str(e):
            raise
        return False


os.chdir(tempfile.mkdtemp(prefix='vlmp_cellbox_'))  # VLMP writes ./working_VLMP


print('1. VLMP, Calvados Hst5')
for v in (1, 2, 3):
    for L, expect in ((127.4, False), (131.9, False), (132.1, True), (150.0, True)):
        check(f'C{v} box {L} A {"accepted" if expect else "refused"}', vlmp_accepts(L, v) == expect)


def ff(box, entries):
    return {'global': {'ensemble': {'labels': ['box', 'temperature'], 'data': [[box, 300.0]]}},
            'topology': {'forceField': entries}}


def refused(sim):
    try:
        checkCellListBox(sim, 'test')
        return False
    except ValueError:
        return True


print('2. helper on hand-made force fields')
nl = {'type': ['VerletConditionalListSet', 'nonExcluded'], 'parameters': {'cutOffVerletFactor': 1.5}}
lj = {'type': ['NonBonded', 'LennardJonesType1'], 'parameters': {'cutOffFactor': 2.5, 'condition': 'nonExcluded'},
      'labels': ['name_i', 'name_j', 'epsilon', 'sigma'], 'data': [['A', 'A', 1.0, 1.0], ['A', 'B', 1.0, 2.0]]}
# cell = 1.5 x 2.5 x 2.0 = 7.5 -> 3 cells need 22.5
check('cutOffFactor x max sigma: box 22.4 refused', refused(ff([22.4, 30, 30], {'nl': nl, 'lj': lj})))
check('cutOffFactor x max sigma: box 22.6 accepted', checkCellListBox(ff([22.6, 30, 30], {'nl': nl, 'lj': lj})) == 3)
kh = {'type': ['NonBonded', 'KimHummer'], 'parameters': {'cutOffNP': 10.0, 'cutOffDH': 20.0}}
nl0 = {'type': ['VerletConditionalListSet', 'nonExcluded'], 'parameters': {}}
# default factor 1.1, largest cutoff 20 -> cell 22, 3 cells need 66
check('cutOffNP/cutOffDH, default factor: box 65 refused', refused(ff([65, 65, 65], {'nl': nl0, 'kh': kh})))
check('cutOffNP/cutOffDH, default factor: box 67 accepted', checkCellListBox(ff([67, 67, 67], {'nl': nl0, 'kh': kh})) == 3)
check('no neighbour list: not checked', checkCellListBox(ff([1, 1, 1], {'kh': kh})) is None)

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
