#!/usr/bin/env python3
"""UAMMD-structured inputs (VLMP, Calvados model) for the radius-of-gyration test.

    python make_vlmp_rg.py [--out uammd_rg] [--time-ns 1000] [--equil-ns 20] [--versions 1 2 3]

Same systems and settings as calvados_rg.py (proteins.py): one chain per simulation, cubic box of side
(N-1)*3.8+40 A, BBK (Langevin) 10 fs, friction 0.01 1/ps, the exact CALVADOS model of VLMP (defaults).
One simulation set per protein and version (different temperatures and salt cannot share a set):
OUT/simulationSets/simulationSet_<k>/ with simulation folder <protein>_C<version>/ containing
  rg.dat         unweighted radius of gyration every 10 ps (UAMMD GyrationRadius, A)
  traj.lammpstrj positions every 100 ps (unwrapped; for the mass-weighted Rg)
OUT/index.txt lists set -> simulation. Run each set with UAMMDlauncher simulationSet_<k>.json (from inside
its folder); analyse with analyse_rg.py. Run without -I: VLMP imports ./working_VLMP.
"""
import argparse, os, sys, json, glob
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, '')
from proteins import PROTEINS
import VLMP
from VLMP.utils.units import picosecond2KcalMol_A_time

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='uammd_rg'); ap.add_argument('--time-ns', type=float, default=1000.0)
ap.add_argument('--equil-ns', type=float, default=20.0)
ap.add_argument('--versions', type=int, nargs='+', default=[1, 2, 3])
a = ap.parse_args()

ps = picosecond2KcalMol_A_time()
dt = 0.01                                                             # ps
nsteps = int(round((a.equil_ns + a.time_ns) * 1000 / dt))
pool = []
for v in a.versions:
    for key, p in PROTEINS.items():
        N = len(p['fasta'])
        L = (N - 1) * 3.8 + 40.0                                      # A
        name = f'{key}_C{v}'
        pool.append({
            'system': [{'type': 'simulationName', 'parameters': {'simulationName': name}},
                       {'type': 'backup', 'parameters': {'backupIntervalStep': 10000000}}],
            'units': [{'type': 'KcalMol_A'}],
            'types': [{'type': 'basic'}],
            'ensemble': [{'type': 'NVT', 'parameters': {'box': [L, L, L], 'temperature': float(p['temp'])}}],
            'integrators': [{'type': 'BBK', 'parameters': {'timeStep': dt * ps, 'frictionConstant': 0.01 / ps,
                                                           'integrationSteps': nsteps}}],
            'models': [{'type': 'Calvados', 'parameters': {'sequence': p['fasta'], 'version': v,
                                                           'ionicStrength': p['ionic'] * 1000.0, 'pH': p['pH']}}],
            'simulationSteps': [
                {'type': 'info', 'parameters': {'intervalStep': 1000000}},
                {'type': 'gyrationRadius', 'parameters': {'intervalStep': 1000, 'outputFilePath': 'rg.dat'}},
                {'type': 'saveState', 'parameters': {'intervalStep': 10000, 'outputFilePath': 'traj',
                                                     'outputFormat': 'lammpstrj', 'pbc': False}},
            ]})

os.makedirs(a.out, exist_ok=True)
os.chdir(a.out)
vlmp = VLMP.VLMP('working_VLMP')
vlmp.loadSimulationPool(pool)
vlmp.distributeSimulationPool('one')                  # one simulation per set
vlmp.setUpSimulation('.')
with open('index.txt', 'w') as f:
    f.write(f'# {nsteps} steps of {dt} ps ({a.equil_ns} ns equilibration + {a.time_ns} ns)\n')
    for js in sorted(glob.glob('simulationSets/simulationSet_*/simulationSet_*.json'),
                     key=lambda s: int(s.split('_')[-1].split('.')[0])):
        names = [d for d in os.listdir(os.path.dirname(js)) if os.path.isdir(os.path.join(os.path.dirname(js), d))]
        f.write(f'{os.path.dirname(js)} {" ".join(names)}\n')
print(open('index.txt').read())
