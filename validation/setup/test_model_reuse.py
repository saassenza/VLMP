#!/usr/bin/env python3
"""Test of the reuse of the models repeated in a simulation pool (VLMP/utils/modelReuse.py).

    PYTHONPATH=<VLMP repo> python test_model_reuse.py        # exit status 0 = all passed

The simulations must be identical with and without reuse. The pool has MADna (both variants), Calvados, two copies of a
model in the same simulation, operations that move the particles, and different temperatures, parameters and masses.
Also checked: how many models are really built, that a model with random numbers is never reused, and that nothing stays
stored at the end.
Run without -I so that PYTHONPATH selects the VLMP of the repository.
"""
import os, sys, json, tempfile, logging
import numpy as np
sys.path.insert(0, '')
import VLMP
import VLMP.components.models as models
import VLMP.utils.modelReuse as reuse
logging.disable(logging.CRITICAL)
os.chdir(tempfile.mkdtemp(prefix='vlmp_reuse_'))

ok = True


def check(name, good):
    global ok
    ok &= bool(good)
    print(f'  [{"OK" if good else "FAIL"}] {name}')


########################## 1. POOL
def simulation(name, modelList, temperature=300.0, position=None, selection=None, box=2000.0):
    sim = {'system': [{'type': 'simulationName', 'parameters': {'simulationName': name}}],
           'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
           'ensemble': [{'type': 'NVT', 'parameters': {'box': [box, box, box], 'temperature': temperature}}],
           'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.1, 'frictionConstant': 0.1, 'integrationSteps': 10}}],
           'models': modelList}
    if position is not None:
        sim['modelOperations'] = [{'type': 'setCenterOfMassPosition', 'parameters': {'position': position, 'selection': selection}}]
        sim['modelExtensions'] = [{'type': 'constantForceBetweenCentersOfMass',
                                   'parameters': {'force': 1.0 + position[0], 'selection1': f'{selection} basePairIndex 1',
                                                  'selection2': f'{selection} basePairIndex 5'}}] if selection == 'dna' else []
    return sim


dna     = {'type': 'MADna', 'name': 'dna', 'parameters': {'sequence': 'CAAGATGCGTAC'}}
dnaFast = {'type': 'MADna', 'name': 'dna', 'parameters': {'sequence': 'CAAGATGCGTAC', 'variant': {'fast': {}}}}
dnaSalt = {'type': 'MADna', 'name': 'dna', 'parameters': {'sequence': 'CAAGATGCGTAC', 'ionicStrength': 50.0}}
idpA    = {'type': 'Calvados', 'name': 'idpA', 'parameters': {'sequence': 'DSHAKRHHGYKRKFHEKHHSHRGY', 'pH': 7.0}}
idpB    = dict(idpA, name='idpB')

pool  = [simulation(f'dna_{i}', [dna], position=[10.0*i, 0.0, 0.0], selection='dna') for i in range(4)]            # 1 build
pool += [simulation(f'fast_{i}', [dnaFast]) for i in range(2)]                                                      # 1
pool += [simulation('salt', [dnaSalt])]                                                                             # 1
pool += [simulation(f'hot_{i}', [dna], temperature=320.0) for i in range(2)]                                        # 1
pool += [simulation(f'two_{i}', [idpA, idpB], position=[0.0, 0.0, 50.0+i], selection='idpB') for i in range(2)]     # 1
pool += [simulation('last', [dna], position=[0.0, 7.0, 0.0], selection='dna', box=1000.0)]                          # 1 (box)

########################## 2. SAME SIMULATIONS, FEWER MODELS BUILT
built = []
for cls in (models.MADna, models.Calvados):
    def counted(self, *args, _init=cls.__init__, **kwargs):
        built.append(type(self).__name__)
        _init(self, *args, **kwargs)
    cls.__init__ = counted

result = {}
for mode in (False, True):
    built.clear()
    before = json.dumps(pool)
    v = VLMP.VLMP()
    v.loadSimulationPool(pool, reuseModels=mode)
    result[mode] = {name: json.dumps(sim.sim if hasattr(sim, 'sim') else dict(sim), default=float) for name, sim in v.simulations.items()}
    expected = 6 if mode else 14
    check(f'reuse {mode}: {len(built)} models built (expected {expected})', len(built) == expected)
    check(f'reuse {mode}: the pool is not modified', json.dumps(pool) == before)
check('same simulations', list(result[False]) == list(result[True]) and len(result[True]) == len(pool))
for name in result[False]:
    check(f'{name}: identical ({len(result[False][name])} characters)', result[False][name] == result[True][name])
check('moved copies are different from each other', result[True]['dna_0'] != result[True]['dna_1'])

########################## 3. THE STORED MODELS ARE DELETED, AND DERIVED CLASSES ARE NOT REUSED
class Derived(models.MADna):
    pass


info = [simulation(f's{i}', [dna]) for i in range(3)]
r = reuse.modelReuse(info, lambda t: models.MADna)
units, ensemble = object(), None


class Types:
    n = 0
    def addType(self, **k): self.n += 1


class Dummy:                                     # stands for a model: adds two types
    def __init__(self, types):
        types.addType(name='A'); types.addType(name='B')


sys.modules['__main__'].Dummy = Dummy
sizes, types = [], [Types() for _ in info]
copies = []
for s, t in zip(info, types):
    copies.append(r.get(s, 'MADna', dna['parameters'], lambda: Dummy(t), 'x', units, t, ensemble))
    sizes.append(len(r._stored))
check(f'stored models after each use: {sizes}', sizes == [1, 1, 0])
check('every simulation has the types', [t.n for t in types] == [2, 2, 2])
check('every copy is a different object, with its own components', len({id(c) for c in copies}) == 3
      and all(c._types is t for c, t in zip(copies, types)))
check('derived class: not reused', reuse.modelReuse(info, lambda t: Derived)._pending == {})
check('unknown model: not reused', reuse.modelReuse(info, lambda t: None)._pending == {})

########################## 4. MODELS WITH RANDOM NUMBERS
reusable = {n for n, c in vars(models).items() if isinstance(c, type) and vars(c).get('reusable', False)}
check(f'reusable models: {sorted(reusable)}', reusable == {'MADna', 'Calvados'})
for n in sorted(reusable):
    source = open(sys.modules[getattr(models, n).__module__].__file__).read()
    check(f'{n}: no random numbers in its file', 'random' not in source)
np.random.seed(1)
wlc = {'type': 'IDP', 'name': 'idp', 'parameters': {'sequence': 'DSHAKRHHGY'}}
v = VLMP.VLMP()
v.loadSimulationPool([simulation(f'r{i}', [wlc]) for i in range(2)])
x = [v.simulations[f'r{i}']['state']['data'] for i in range(2)]
check('IDP: the two copies have different coordinates', x[0] != x[1])

print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
