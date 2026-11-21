#!/usr/bin/env python3
"""UAMMD-structured inputs (VLMP, Calvados model) for the radius-of-gyration test.

    python make_vlmp_rg.py [--out uammd_rg] [--time-ns 1000] [--equil-ns 20] [--versions 1 2 3] [--mode batch|one]
                           [--proteins NAME ...] [--set-offset K] [--box L|auto]

Same systems and settings as calvados_rg.py (proteins.py): one chain per simulation, BBK (Langevin) 10 fs,
friction 0.01 1/ps, the exact CALVADOS model of VLMP (defaults).
--mode batch (default): simulations are batched in UAMMD-structured simulation sets (one process advances all
  of them; batches never interact: the Verlet list pairs only particles with the same batchId). A set can only
  contain simulations with the same ensemble and the same force-field parameters, i.e. the same temperature,
  ionic strength (Debye-Hueckel parameters), pH and CALVADOS version. Same pH: the charge of the HIS type
  depends on it, and pyUAMMD merges same-name types with different properties into duplicate entries (UAMMD
  then aborts: "Type name HIS already exists"). Different versions are kept apart also when
  the cutoffs are equal (C2, C3): pyUAMMD (appending/forceField.py, batchId mode) drops the per-type table of a
  batch whose table equals one already in the set and labels the first different table batchId 1, so mixed
  tables give wrong Ashbaugh-Hatch parameters; with one version per set the table is shared by all batches.
--box: cubic box side in A, default 10000 for every set: one isolated chain per simulation (dilute), so any box
  larger than the chain plus twice the cutoff (40 A) is equivalent, and a large box costs nothing in UAMMD
  (each particle visits only its 27 neighbour cells; cell-list memory ~ (L/44 A)^3 cells, 10000 A: 1.2e7 cells, ~100 MB of GPU memory).
  10000 A >= the box of the official package's rule, (N-1)*3.8+40 A, for every protein here (PNt: 1305 A), so
  even a fully stretched chain fits; a smaller --box that breaks this rule gives a warning. This applies to
  dilute single-chain systems only: condensed systems (slabs, many chains) need their own box.
  --box auto: the box of the first runs (21/11/2026), max((N-1)*3.8+40, 150) A per set (largest of its chains).
  Never below 3 x 1.1 (Verlet factor) x 40 A (largest cutoff, Debye-Hueckel) = 132 A: with fewer than 3 cells per
  dimension the UAMMD cell list visits the neighbour cell twice and pairs in it interact twice, silently (found
  2026-11-21: Hst5, box 127.4 A, Rg 2.5% too small; UAMMD-structured WISHLIST item 4; VLMP refuses such boxes).
--mode one: one simulation per set (the layout of the first runs, 21/11/2026).
--proteins: only these proteins (keys of proteins.py); --set-offset K: number the sets from K (to add sets to
  an existing session folder: copy simulationSets/simulationSet_* and append index.txt).
OUT/simulationSets/simulationSet_<k>/ with one folder <protein>_C<version>/ per simulation containing
  rg.dat         unweighted radius of gyration every 10 ps (UAMMD GyrationRadius, A)
  traj.lammpstrj positions every 100 ps (unwrapped; for the mass-weighted Rg)
OUT/index.txt lists: set folder, number of beads, simulations. Run each set with UAMMDlauncher
simulationSet_<k>.json from inside its folder (run_rg.sh); analyse with analyse_rg.py.
Run without -I: VLMP imports ./working_VLMP.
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
ap.add_argument('--mode', choices=['batch', 'one'], default='batch')
ap.add_argument('--box', default='10000', help="cubic box side in A, or 'auto' (see docstring)")
ap.add_argument('--proteins', nargs='+', default=list(PROTEINS))
ap.add_argument('--set-offset', type=int, default=0)
a = ap.parse_args()

ps = picosecond2KcalMol_A_time()
MIN_BOX = 150.0                                                       # A, --box auto: >= 3 cells of 1.1 x 40 A
dt = 0.01                                                             # ps
nsteps = int(round((a.equil_ns + a.time_ns) * 1000 / dt))
groups = {}                                                           # batch key -> [(name, protein, version)]
for v in a.versions:
    for key in a.proteins:
        p = PROTEINS[key]
        gk = (p['temp'], p['ionic'], p['pH'], v) if a.mode == 'batch' else (key, v)
        groups.setdefault(gk, []).append((f'{key}_C{v}', p, v))
pool, sets = [], []
for members in groups.values():
    need = max((len(p['fasta']) - 1) * 3.8 + 40.0 for _, p, _ in members)   # A, official package's rule
    if a.box == 'auto':
        L = max(need, MIN_BOX)
    else:
        L = float(a.box)
        if L < need:
            print(f'warning: box {L:g} A < (N-1)*3.8+40 = {need:g} A for {[n for n, _, _ in members]}')
    sets.append([name for name, _, _ in members])
    for name, p, v in members:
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
vlmp.simulationSets = sets                            # our grouping; mode "none" keeps it (and checks it)
vlmp.distributeSimulationPool('none')
vlmp.setUpSimulation('.')
if a.set_offset:                                      # renumber simulationSet_k -> simulationSet_(k+offset)
    import shutil
    shutil.rmtree('results', ignore_errors=True)          # symlinks of VLMP (not used here)
    old = sorted(glob.glob('simulationSets/simulationSet_*'), key=lambda s: -int(s.split('_')[-1]))
    for d in old:
        k = int(d.split('_')[-1]); n = f'simulationSet_{k + a.set_offset}'
        os.rename(f'{d}/simulationSet_{k}.json', f'{d}/{n}.json'); os.rename(d, f'simulationSets/{n}')
nbeads = {f'{k}_C{v}': len(p['fasta']) for k, p in PROTEINS.items() for v in (1, 2, 3)}
with open('index.txt', 'w') as f:
    f.write(f'# {nsteps} steps of {dt} ps ({a.equil_ns} ns equilibration + {a.time_ns} ns); mode {a.mode}\n'
            f'# set folder, beads, simulations\n')
    for js in sorted(glob.glob('simulationSets/simulationSet_*/simulationSet_*.json'),
                     key=lambda s: int(s.split('_')[-1].split('.')[0])):
        d = os.path.dirname(js)
        names = sorted(n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n)))
        f.write(f'{d} {sum(nbeads[n] for n in names)} {" ".join(names)}\n')
print(open('index.txt').read())
