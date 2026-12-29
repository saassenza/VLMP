#!/usr/bin/env python3
"""Test of the parameters accepted by MADna, and of the molecules that can be in the same simulation.

    PYTHONPATH=<VLMP repo> python test_inputs.py        # exit status 0 = all passed

  1. wrong sequences and ionic strengths stop with a message that names the problem;
  2. inputModelData: working folder first, then the folder of the model; error if it is in neither;
  3. variant None = standard model;
  4. standard and 'fast' molecules in the same simulation are refused (the electrostatics of the 'fast' ones would be counted
     twice); in the simulations that are accepted, each pair of phosphates of a molecule is counted at most once.
"""
import os, sys, json, itertools, tempfile, logging
import VLMP
import VLMP.components.models as models
os.chdir(tempfile.mkdtemp(prefix='vlmp_inputs_'))
SEQ = 'CAAGATGCGTAC'
ok = True


class Messages(logging.Handler):
    text = ''
    def emit(self, record): self.text += record.getMessage()+'\n'


logger, messages = logging.getLogger('VLMP'), Messages(level=logging.ERROR)
for h in list(logger.handlers): logger.removeHandler(h)
logger.addHandler(messages); logger.propagate = False
logging.getLogger('pyUAMMD').setLevel(logging.CRITICAL)


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


def build(*parameters):
    pool = [{'system': [{'type': 'simulationName', 'parameters': {'simulationName': 's'}}],
             'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
             'ensemble': [{'type': 'NVT', 'parameters': {'box': [1000.0]*3, 'temperature': 300.0}}],
             'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.1, 'frictionConstant': 0.1, 'integrationSteps': 10}}],
             'models': [{'name': f'dna{i}', 'type': 'MADna', 'parameters': {'sequence': SEQ, **p}} for i, p in enumerate(parameters)]}]
    v = VLMP.VLMP(); v.loadSimulationPool(pool); s = v.simulations['s']
    return {'state': s['state'], 'topology': s['topology']}


def refused(message, *parameters):
    messages.text = ''
    try:
        build(*parameters)
    except Exception:
        return message in messages.text
    return False


print('1. sequence and ionic strength')
for s in ('', 'A', 'acgt', 'ACGU', 'ACNT', 'AC GT', 5):
    check(f'sequence {s!r} refused', refused('The sequence has to be', {'sequence': s}))
for I in (0, -10, float('nan'), float('inf'), '150', None):
    check(f'ionicStrength {I!r} refused', refused('The ionic strength (mM) has to be', {'ionicStrength': I}))
standard = build({})
check('ionicStrength 150 (integer) = default', build({'ionicStrength': 150}) == standard)

print('2. inputModelData')
package = os.path.join(os.path.dirname(models.__file__), 'data', 'MADna.json')
check('path in the folder of the model, as before', build({'inputModelData': './data/MADna.json'}) == standard)
data = json.load(open(package)); data['BONDS']['SB/A']['K'] = 1.25
json.dump(data, open('my.json', 'w'))
K = [r[2] for r in build({'inputModelData': 'my.json'})['topology']['forceField']['bonds']['data']]
nA = SEQ.count('A')+SEQ.count('T')   # A in the two strands
check('relative to the working folder', K.count(1.25) == nA)
check('absolute path', build({'inputModelData': package}) == standard)
check('file that does not exist', refused('"other.json" not found', {'inputModelData': 'other.json'}))

print('3. variant')
check('None = standard model', build({'variant': None}) == standard)
check("'fast' = {'fast': {}}", build({'variant': 'fast'}) == build({'variant': {'fast': {}}}))

print('4. several molecules')
fast, legacy = {'variant': 'fast'}, {'legacy': True}
for name, p in (('standard + fast', ({}, fast)), ('fast + standard', (fast, {})), ('fast + fast + legacy', (fast, fast, legacy))):
    check(f'{name} refused', refused('cannot be in the same simulation', *p))
for name, p in (('standard + standard', ({}, {})), ('fast + fast', (fast, fast)), ('standard + legacy', ({}, legacy))):
    top = build(*p)['topology']; ff = top['forceField']
    n = 6*len(SEQ)-2
    P = sorted(r[0] for r in top['structure']['data'] if r[1] == 'P')
    excluded = {r[0]: set(r[1]) for r in ff['nl']['data']}
    bonds = [tuple(sorted(r[:2])) for r in ff['bonds_DH']['data']]
    times = [bonds.count((i, j)) + ('DH' in ff and j not in excluded[i]) for i, j in itertools.combinations(P, 2) if i//n == j//n]
    check(f'{name}: no pair counted twice', max(times) == 1)

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
