#!/usr/bin/env python3
"""Test of the set-up routines rewritten on 2026-12-28 to avoid costs quadratic in the system size.

    PYTHONPATH=<VLMP repo> python test_fast_routines.py        # exit status 0 = all passed

Each one is compared with a direct (slow) calculation:
  1. pointsGrid (random placement in HELIX and SPHEREMULTIBLOB): same answer as the distance to all the points;
  2. SPHEREMULTIBLOB: no overlap between spheres, periodic images included, also with a box taller than wide;
  3. IDP: exclusions = all the pairs up to 3 bonds apart;
  4. ICOSPHERE: dihedrals = all the pairs of faces with a common edge.
"""
import sys, logging
import numpy as np
from icosphere import icosphere
import VLMP
from VLMP.utils.geometry import pointsGrid
from VLMP.components.models.SPHEREMULTIBLOB import SPHEREMULTIBLOB
from VLMP.components.models.IDP import IDP
from VLMP.components.models.ICOSPHERE import ICOSPHERE

logging.getLogger('VLMP').setLevel(logging.CRITICAL)
np.random.seed(1)
ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


########################## 1. pointsGrid
for minDst in (0.3, 1.0, 7.0):
    grid, points, good, nFree = pointsGrid(minDst), np.zeros((0, 3)), True, 0
    for p in np.random.uniform(-5.0, 5.0, (2000, 3)):
        free  = len(points) == 0 or np.min(np.sqrt(np.sum((points - p)**2, axis=1))) > minDst
        good &= grid.isFree(p) == free
        if free:
            grid.add(p)
            points = np.vstack([points, p])
            nFree += 1
    check(f'pointsGrid, minimum distance {minDst}: 2000 checks, {nFree} points added', good)


########################## 2. SPHEREMULTIBLOB
class Types:
    def addType(self, **kwargs): pass


class Ensemble:
    def __init__(self, box): self.box = box
    def getEnsembleComponent(self, name): return {'box': self.box, 'temperature': 300.0}[name]


radius = 5.0
for box, n in (([100.0, 100.0, 100.0], 200), ([80.0, 80.0, 400.0], 200)):
    m = SPHEREMULTIBLOB('s', units=None, types=Types(), ensemble=Ensemble(box), numberOfSpheres=n, particlesPerSphere=12,
                        sphereType='icosphere', K=1.0, radiusOfSphere=radius, particleRadius=1.0, heightStd=box[2]/6)
    centers = np.array([row[1] for row in m.getState()['data']]).reshape(n, 12, 3).mean(axis=1)
    d = centers[:, None, :] - centers[None, :, :]
    d[:, :, :2] -= np.round(d[:, :, :2]/box[0])*box[0]
    dst = np.sqrt(np.sum(d**2, axis=2))[np.triu_indices(n, 1)]
    check(f'SPHEREMULTIBLOB, box {box}: smallest distance {dst.min():.2f} > {2.1*radius:.2f}', dst.min() > 2.1*radius - 1e-9)

########################## 3. IDP
from VLMP.components.units import KcalMol_A
for n in (2, 3, 4, 50):
    m = IDP('i', units=KcalMol_A('KcalMol_A'), types=Types(), ensemble=Ensemble([500.0]*3), sequence=('ARNDCQEGHILKMFPSTWYV'*3)[:n])
    good = m.getForceField()['nl']['data'] == [[i, [j for j in range(n) if j != i and abs(i-j) <= 3]] for i in range(n)]
    check(f'IDP, {n} residues: exclusions', good)

########################## 4. ICOSPHERE
for resolution in (1, 2, 5):
    m = ICOSPHERE.__new__(ICOSPHERE)                 # only the function that builds the dihedrals, without the cache file
    m.logger, m.modelData, m.resolution = logging.getLogger('VLMP'), '/nonexistent', resolution
    faces = icosphere(nu=resolution)[1]
    dihedrals = m._ICOSPHERE__generateDihedrals(faces)
    sets = [set(int(v) for v in f) for f in faces]
    expected = sorted(tuple(sorted(a | b)) + tuple(sorted(a & b)) for i, a in enumerate(sets) for b in sets[i+1:] if len(a & b) == 2)
    check(f'ICOSPHERE, resolution {resolution}: {len(expected)} dihedrals',
          sorted(tuple(sorted(d)) + tuple(sorted(d[1:3])) for d in dihedrals) == expected)

sys.exit(0 if ok else 1)
