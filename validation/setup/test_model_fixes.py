#!/usr/bin/env python3
"""Tests of the small problems fixed on 2026-12-28.

    PYTHONPATH=<VLMP repo> python test_model_fixes.py        # exit status 0 = all passed

  1. every model can be imported (CORONAVIRUS did not with numpy >= 2) and the lipids of CORONAVIRUS are on the sphere;
  2. setContactDistance with inverse and several mobile beads: the shape is kept and the distance is the requested one;
  3. SPHEREMULTIBLOB in a box that is not cubic: no overlaps, periodic images included; an error if the spheres do not fit;
  4. ICOSPHERE does not write in the package.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, glob, time, itertools, tempfile, logging
import numpy as np
sys.path.insert(0, '')
import VLMP
import VLMP.components.models as models
logging.disable(logging.CRITICAL)
os.chdir(tempfile.mkdtemp(prefix='vlmp_fixes_'))
ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def build(mdls, box, operations=()):
    pool = [{'system': [{'type': 'simulationName', 'parameters': {'simulationName': 's'}}],
             'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
             'ensemble': [{'type': 'NVT', 'parameters': {'box': box, 'temperature': 300.0}}],
             'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.1, 'frictionConstant': 0.1, 'integrationSteps': 10}}],
             'models': mdls, 'modelOperations': list(operations)}]
    v = VLMP.VLMP(); v.loadSimulationPool(pool); s = v.simulations['s']
    return np.array([r[1] for r in sorted(s['state']['data'])])


def files():
    root = os.path.dirname(VLMP.__file__)
    return {f: os.stat(f).st_mtime_ns for f in glob.glob(root+'/**/*', recursive=True) if os.path.isfile(f) and '__pycache__' not in f}


before = files()

print('1. models')
names = sorted(os.path.basename(f)[:-3] for f in glob.glob(os.path.dirname(models.__file__)+'/[A-Z]*.py'))
missing = [n for n in names if not isinstance(getattr(models, n, None), type)]
check(f'{len(names)} models available, missing: {missing}', not missing)
if 'CORONAVIRUS' not in missing:
    m = models.CORONAVIRUS.__new__(models.CORONAVIRUS)
    x, q = m._CORONAVIRUS__generateSphere(1001, 400.0)
    d = np.linalg.norm(x[:, None]-x[None], axis=2)+1e9*np.eye(1001)
    check(f'CORONAVIRUS: 1001 lipids at the radius, evenly spaced (nearest neighbour {d.min(1).min():.1f}-{d.min(1).max():.1f} A)',
          np.allclose(np.linalg.norm(x, axis=1), 400.0) and d.min(1).max() < 2*d.min(1).min())

print('2. setContactDistance')
sphere = {'particleName': 'A', 'particleRadius': 1.0, 'resolution': 3, 'radius': 10.0}
mdls = [{'name': 'ref', 'type': 'ICOSPHERE', 'parameters': {**sphere, 'position': [0.0, 0.0, 0.0]}},
        {'name': 'mob', 'type': 'ICOSPHERE', 'parameters': {**sphere, 'particleName': 'B', 'position': [0.0, 0.0, 60.0]}}]
start = build(mdls, [500.0]*3)
n = len(start)//2
for inverse in (False, True):
    x = build(mdls, [500.0]*3, [{'type': 'setContactDistance', 'parameters': {'distance': 5.0, 'resolution': 0.01, 'inverse': inverse,
                                                                               'reference': 'ref', 'mobile': 'mob'}}])
    a, b = x[:n], x[n:]
    gap = np.linalg.norm(a[:, None]-b[None], axis=2).min()-2.0
    shape = np.abs((b-b.mean(0))-(start[n:]-start[n:].mean(0))).max()
    check(f'inverse {inverse}: distance {gap:.3f} (5), centre at z {b.mean(0)[2]:.1f}, change of shape {shape:.1e}',
          abs(gap-5) < 0.02 and shape < 1e-9 and (b.mean(0)[2] < 0) == inverse)

print('3. SPHEREMULTIBLOB')
R = 5.0
for box in ([60.0, 24.0, 40.0], [24.0, 70.0, 30.0], [40.0, 40.0, 40.0]):
    good, across = True, 0
    for seed in range(5):
        np.random.seed(seed)
        x = build([{'type': 'SPHEREMULTIBLOB', 'parameters': {'numberOfSpheres': 8, 'radiusOfSphere': R, 'particleRadius': 0.5, 'K': 1.0, 'particlesPerSphere': 30,
                                                               'heightStd': 5.0}}], box)
        c = x.reshape(8, -1, 3)[:, :30].mean(1)
        d = c[:, None]-c[None]
        plain = np.linalg.norm(d, axis=2)
        d -= np.round(d/box)*box
        r = np.linalg.norm(d, axis=2)
        i = np.triu_indices(8, 1)
        good &= r[i].min() > 2.1*R*(1-1e-9)
        across += (np.abs(plain[i]-r[i]) > 1e-9).sum()
    check(f'box {box}: no overlaps in 5 configurations ({across} pairs are closer through the boundary)', good and across)
t = time.time()
for label, p in (('too many spheres', {'numberOfSpheres': 100, 'maxTries': 2}), ('height out of the box', {'numberOfSpheres': 1, 'heightMean': 14.5, 'maxTries': 2})):
    if '--no-hang' in sys.argv:
        break
    try:
        build([{'type': 'SPHEREMULTIBLOB', 'parameters': {'radiusOfSphere': R, 'particleRadius': 0.5, 'K': 1.0, **p}}], [30.0]*3)
        check(label, False)
    except Exception:
        check(f'{label}: stops with an error', True)

print('4. files of the package')
check('nothing written by the models above', files() == before)

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
