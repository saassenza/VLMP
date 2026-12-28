#!/usr/bin/env python3
"""Test of Calvados with several pH values in the same simulation set.

    PYTHONPATH=<VLMP repo> python test_pH.py        # exit status 0 = all passed

The types are the same at any pH; the charges used by UAMMD-structured are those of the state (one per particle), checked
here against Henderson-Hasselbalch, also after the simulations are merged. Protein_DNA computes the products of charges
between DNA and protein at the pH of the protein. The legacy model writes no charges per particle: its types must keep the
pH of the model.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, glob, json, tempfile, logging
sys.path.insert(0, '')
import VLMP
logging.disable(logging.CRITICAL)
os.chdir(tempfile.mkdtemp(prefix='vlmp_pH_'))

SEQUENCE = 'DSHAKBHHGOKRE'          # B = phosphoserine, O = phosphothreonine
PH       = [5.0, 6.0, 7.4, 9.0]
ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def charges(sequence, pH, termini=True):
    q = [{'D': -1.0, 'E': -1.0, 'K': 1.0, 'R': 1.0, 'H': 1/(1+10**(pH-6.0)),
          'B': -1-1/(1+10**(6.01-pH)), 'O': -1-1/(1+10**(6.3-pH))}.get(s, 0.0) for s in sequence]
    if termini: q[0] += 1.0; q[-1] -= 1.0
    return q


def simulation(name, model, parameters):
    return {'system': [{'type': 'simulationName', 'parameters': {'simulationName': name}}],
            'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
            'ensemble': [{'type': 'NVT', 'parameters': {'box': [1000.0]*3, 'temperature': 300.0}}],
            'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.1, 'frictionConstant': 0.1, 'integrationSteps': 10}}],
            'models': [{'type': model, 'parameters': parameters}],
            'simulationSteps': [{'type': 'info', 'parameters': {'intervalStep': 5}}]}


def load(pool):
    v = VLMP.VLMP(); v.loadSimulationPool(pool); return v


def typeTable(sim):
    t = sim['global']['types']
    return [dict(zip(t['labels'], row)) for row in t['data']]


close = lambda a, b: len(a) == len(b) and all(abs(x-y) < 1e-12 for x, y in zip(a, b))

print('1. Calvados, one set with several pH')
v = load([simulation(f'pH{p}', 'Calvados', {'sequence': SEQUENCE, 'version': 2, 'pH': p}) for p in PH])
sims = [v.simulations[f'pH{p}'] for p in PH]
check('same types at every pH', all(typeTable(s) == typeTable(sims[0]) for s in sims))
for p, s in zip(PH, sims):
    i = s['state']['labels'].index('charge')
    check(f'pH {p}: charge of each particle', close([d[i] for d in s['state']['data']], charges(SEQUENCE, p)))
v.distributeSimulationPool('none')               # all in one set
v.setUpSimulation('merged')
files = glob.glob('merged/simulationSets/*/simulationSet_*.json')
merged = json.load(open(files[0]))
i = merged['state']['labels'].index('charge')
check(f'merged in {len(files)} set, charges in order', len(files) == 1 and
      close([d[i] for d in merged['state']['data']], sum((charges(SEQUENCE, p) for p in PH), [])))
default = load([simulation('d', 'Calvados', {'sequence': SEQUENCE, 'version': 2})]).simulations['d']
check('default pH = 7.4', json.dumps(default['state']) == json.dumps(sims[2]['state']))

print('2. legacy: the types have the pH of the model')
for p in PH:
    s = load([simulation('l', 'Calvados', {'sequence': 'DSHAK', 'version': 2, 'pH': p, 'legacy': True})]).simulations['l']
    q = {t['name']: t['charge'] for t in typeTable(s)}
    check(f'pH {p}: HIS {q["HIS"]:.4f}, no charges in the state', abs(q['HIS']-1/(1+10**(p-6.0))) < 1e-12
          and 'charge' not in s['state']['labels'])

print('3. Protein_DNA')
for p in PH:
    s = load([simulation('c', 'Protein_DNA', {'proteinModel': 'Calvados', 'dnaModel': 'MADna', 'dnaProteinInteraction': 'hard',
              'proteinParameters': {'sequence': 'DSHAKHE', 'version': 3, 'pH': p}, 'dnaParameters': {'sequence': 'CAAGATG'}})]).simulations['c']
    e = s['topology']['forceField']['inter_WCA_DH']
    row = {(r[0], r[1]): dict(zip(e['labels'], r))['chargeProduct'] for r in e['data']}
    his = 1/(1+10**(p-6.0))
    i = s['state']['labels'].index('charge')
    check(f'pH {p}: HIS-P {row["HIS", "P"]:.4f}, HIS-HIS, LYS-P; charges of the protein in the state',
          abs(row['HIS', 'P']+his) < 1e-12 and abs(row['P', 'HIS']+his) < 1e-12 and abs(row['HIS', 'HIS']-his**2) < 1e-12
          and abs(row['LYS', 'P']+1) < 1e-12 and close([d[i] for d in s['state']['data']][:7], charges('DSHAKHE', p)))

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
