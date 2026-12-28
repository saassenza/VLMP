#!/usr/bin/env python3
"""Test that the properties of the particles are read by particle id, not by row (idsHandler, VLMP/components/__init__.py).

    PYTHONPATH=<VLMP repo> python test_particle_order.py        # exit status 0 = all passed

  1. MADna, whose structure is not sorted by particle: setCenterOfMassPosition puts the real centre of mass on the
     requested point, also for one of two molecules;
  2. mass, radius, position and modelId of each particle, for MADna + Calvados + MADna, against the simulation;
  3. the same after shuffling the rows of the state and of the structure of every model, and writing positions.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, random, tempfile, logging
import numpy as np
sys.path.insert(0, '')
import VLMP
from VLMP.components import idsHandler
import VLMP.components.models as models
import VLMP.components.units as units
import VLMP.components.types as types
import VLMP.components.ensembles as ensembles
logging.disable(logging.CRITICAL)
os.chdir(tempfile.mkdtemp(prefix='vlmp_order_'))
random.seed(1)
ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def dna(name, n):
    return name, 'MADna', {'sequence': ''.join(random.choice('ACGT') for _ in range(n))}


print('1. setCenterOfMassPosition')
A, B = dna('A', 40), dna('B', 15)
target = [10.0, -20.0, 30.0]
pool = [{'system': [{'type': 'simulationName', 'parameters': {'simulationName': 's'}}],
         'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
         'ensemble': [{'type': 'NVT', 'parameters': {'box': [1000.0]*3, 'temperature': 300.0}}],
         'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.1, 'frictionConstant': 0.1, 'integrationSteps': 10}}],
         'models': [{'name': n, 'type': t, 'parameters': p} for n, t, p in (A, B)],
         'modelOperations': [{'type': 'setCenterOfMassPosition', 'parameters': {'position': target, 'selection': 'B'}}]}]
v = VLMP.VLMP(); v.loadSimulationPool(pool); s = v.simulations['s']
massOf = {r[0]: r[1] for r in s['global']['types']['data']}
typeOf = {r[0]: r[1] for r in s['topology']['structure']['data']}
x = {r[0]: np.array(r[1]) for r in s['state']['data']}
ids = range(40*6-2, 40*6-2+15*6-2)
m = np.array([massOf[typeOf[i]] for i in ids])
com = sum(mi*x[i] for mi, i in zip(m, ids))/m.sum()
check(f'centre of mass at {np.round(com, 6)}', np.abs(com-target).max() < 1e-9)

print('2-3. properties of each particle')
u = units.KcalMol_A(name='KcalMol_A')
t = types.basic(name='t', units=u)
e = ensembles.NVT(name='e', units=u, types=t, box=[1000.0]*3, temperature=300.0)
for shuffled in (False, True):
    mdls, offset, expected = [], 0, []
    for k, (n, typ, p) in enumerate((A, ('P', 'Calvados', {'sequence': 'DSHAKRHHGY'}), B)):
        mdl = getattr(models, typ)(name=n, units=u, types=t, ensemble=e, **p)
        mdl.setIdOffset(offset)
        st, sr = mdl.getState(), mdl.getStructure()
        byId = {r[0]: r[1] for r in sr['data']}
        info = t.getTypes()
        for r in sorted(st['data']):
            expected.append((info[byId[r[0]]]['mass'], info[byId[r[0]]]['radius'], list(r[1]), k))
        offset += len(st['data'])
        if shuffled:
            random.shuffle(st['data']); random.shuffle(sr['data'])
        mdls.append(mdl)
    h, ids = idsHandler(mdls), list(range(offset))
    label = 'rows shuffled' if shuffled else 'rows as built'
    check(f'{label}: mass',     h._getIdsProperty(ids, 'mass')   == [q[0] for q in expected])
    check(f'{label}: radius',   h._getIdsProperty(ids, 'radius') == [q[1] for q in expected])
    check(f'{label}: position', [list(q) for q in h._getIdsState(ids, 'position')] == [q[2] for q in expected])
    # the numbers only tell the molecules apart (they need not be consecutive)
    pairs = set(zip(h._getIdsStructure(ids, 'modelId'), [q[3] for q in expected]))
    check(f'{label}: a different modelId for each molecule', len(pairs) == 3 == len({p[0] for p in pairs}))
    new = [[float(i), 2.0*i, -1.0*i] for i in ids]
    h._setIdsState(ids, 'position', new)
    written, offset = {}, 0
    for mdl in mdls:
        written.update({r[0]+offset: r[1] for r in mdl.getState()['data']}); offset += len(mdl.getState()['data'])
    check(f'{label}: positions written to the right particles', [written[i] for i in ids] == new)

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
