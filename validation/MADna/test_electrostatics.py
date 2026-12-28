#!/usr/bin/env python3
"""Test of the electrostatics of MADna: every pair of phosphates interacts, consecutive phosphates included.

    PYTHONPATH=<VLMP repo> python test_electrostatics.py        # exit status 0 = all passed

The energies are computed here from the files written by VLMP: neighbour list (without its exclusions) + bonds.
  1. each pair of phosphates is counted exactly once;
  2. 12-mer of the reference, 150 mM, 300 K: with the constants of LAMMPS (dielectric 78, kappa = sqrt(I/T)/5.57195) the energy is
     the one of the LAMMPS implementation of the authors (ecoul = 3.677 kcal/mol; 1.704 without consecutive phosphates);
  3. with the constants of VLMP; other salt and temperature: every bond has the parameters of the neighbour-list term;
  4. legacy: same files without the new entry; 'fast': does not change with legacy, fastFactor is used;
  5. Protein_DNA inherits the bonds.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, json, itertools, tempfile, logging
import numpy as np
sys.path.insert(0, '')
import VLMP
logging.disable(logging.CRITICAL)
os.chdir(tempfile.mkdtemp(prefix='vlmp_dh_'))
ok = True
SEQ = 'CAAGATGCGTAC'
ELECOEF = 332.0716


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def build(parameters, model='MADna', T=300.0):
    pool = [{'system': [{'type': 'simulationName', 'parameters': {'simulationName': 's'}}],
             'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
             'ensemble': [{'type': 'NVT', 'parameters': {'box': [1000.0]*3, 'temperature': T}}],
             'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.1, 'frictionConstant': 0.1, 'integrationSteps': 10}}],
             'models': [{'type': model, 'parameters': parameters}]}]
    v = VLMP.VLMP(); v.loadSimulationPool(pool); s = v.simulations['s']
    return {'state': s['state'], 'topology': s['topology'], 'global': s['global']}


def phosphates(sim):
    return [r[0] for r in sim['topology']['structure']['data'] if r[1] == 'P']


def pairs(sim, nl='nl', bonds='bonds_DH'):
    ff, P = sim['topology']['forceField'], sorted(phosphates(sim))
    excluded = {r[0]: set(r[1]) for r in ff[nl]['data']}
    listed = [(i, j) for i, j in itertools.combinations(P, 2) if j not in excluded.get(i, ())]
    return listed, [tuple(sorted(r[:2])) for r in ff.get(bonds, {'data': []})['data']]


def energy(sim, which, eps, lam, cut, elecoef):
    x = {r[0]: np.array(r[1]) for r in sim['state']['data']}
    r = np.array([np.linalg.norm(x[i]-x[j]) for i, j in which])
    r = r[r < cut]
    return (elecoef*0.36/eps*np.exp(-r/lam)/r).sum()


print('1-2. pairs, and energy with the constants of LAMMPS')
new, old = build({'sequence': SEQ}), build({'sequence': SEQ, 'legacy': True})
listed, bonded = pairs(new)
allPairs = sorted(itertools.combinations(sorted(phosphates(new)), 2))
check(f'{len(listed)} pairs in the list + {len(bonded)} bonds = all the {len(allPairs)} pairs, once each',
      sorted(listed+bonded) == allPairs and len(bonded) == 20)
lam = 5.57195*np.sqrt(300.0/150.0)
e = energy(new, listed+bonded, 78.0, lam, 4*lam, 332.06371)
eOld = energy(old, sum(pairs(old), []), 78.0, lam, 4*lam, 332.06371)
check(f'energy {e:.3f} kcal/mol, LAMMPS 3.677', abs(e-3.677) < 1e-3)
check(f'legacy: {eOld:.3f} kcal/mol, expected 1.704', abs(eOld-1.704) < 1e-3)

print('3. parameters of the bonds')
for I, T, factor in ((150.0, 300.0, 4.0), (50.0, 310.0, 3.0), (1000.0, 290.0, 4.0)):
    s = build({'sequence': SEQ, 'ionicStrength': I, 'debyeFactor': factor}, T=T)
    ff = s['topology']['forceField']
    p = ff['DH']['parameters']
    good = all(np.allclose(r[2:], [0.36, p['dielectricConstant'], p['debyeLength'], p['cutOffFactor']*p['debyeLength']],
                           rtol=1e-12) for r in ff['bonds_DH']['data'])
    check(f'I {I} mM, T {T} K, debyeFactor {factor}: same constants as the neighbour-list term '
          f'(eps {p["dielectricConstant"]:.3f}, Debye length {p["debyeLength"]:.4f} A)', good)
p = new['topology']['forceField']['DH']['parameters']
print('     energy with the constants of VLMP, 150 mM, 300 K: %.4f kcal/mol' %
      energy(new, listed+bonded, p['dielectricConstant'], p['debyeLength'], 4*p['debyeLength'], ELECOEF))

print('4. legacy and fast')
a, b = json.loads(json.dumps(new)), json.loads(json.dumps(old))
a['topology']['forceField'].pop('bonds_DH')
check('legacy = the new model without bonds_DH', a == b)
fast = {'sequence': SEQ*3, 'variant': {'fast': {}}}
check('fast: the same with legacy', build(fast) == build({**fast, 'legacy': True}))
n = [len(build({**fast, 'variant': {'fast': {'fastFactor': f}}})['topology']['forceField']['bonds_DH']['data']) for f in (1, 2)]
check(f'fast: fastFactor is used ({n[0]} and {n[1]} pairs)', n[1] > n[0])
check('very short sequences: 2 bp (no consecutive phosphates), 3 bp', 'bonds_DH' not in build({'sequence': 'AC'})['topology']['forceField']
      and len(build({'sequence': 'ACG'})['topology']['forceField']['bonds_DH']['data']) == 2)

print('5. Protein_DNA')
for legacy in (False, True):
    s = build({'proteinModel': 'Calvados', 'dnaModel': 'MADna', 'proteinParameters': {'sequence': 'MKRAKDEHGS'},
               'dnaParameters': {'sequence': SEQ, 'legacy': legacy}, 'dnaProteinInteraction': 'hard'}, model='Protein_DNA')
    l, b = pairs(s, bonds='bonds_DH_DNA')
    P = sorted(itertools.combinations(sorted(phosphates(s)), 2))
    check(f'legacy {legacy}: {len(l)}+{len(b)} pairs of {len(P)}', sorted(l+b) == P if not legacy else (b == [] and len(l) == len(P)-20))

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
