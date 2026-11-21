#!/usr/bin/env python3
"""Reference radius of gyration of one IDP with the official CALVADOS package (OpenMM, CPU).

    python calvados_rg.py PROTEIN VERSION [--time-ns 1000] [--equil-ns 20] [--threads 1] [--out ref]

PROTEIN: key of proteins.PROTEINS; VERSION: 1, 2 or 3. Run with an environment that has the CALVADOS package
(github.com/KULL-Centre/CALVADOS, tested with v0.9.1) and OpenMM.
Set-up as in the CALVADOS papers: single chain, charged termini, His charge from the pH, cubic box of side
(N-1)*0.38+4 nm, Langevin (LangevinMiddleIntegrator) 10 fs, friction 0.01 1/ps, AH cutoff 2.0 nm (versions 2,
3) or 4.0 nm (version 1), Yukawa cutoff 4.0 nm, residue tables in ../data. After equil-ns, the mass-weighted
radius of gyration (MW + 2 Da N-term, + 16 Da C-term, as in the authors' analysis) and the unweighted one are
written every 10 ps to OUT/<PROTEIN>_C<VERSION>.rg (columns: time/ns, Rg_mass/nm, Rg_unweighted/nm).
"""
import argparse, os, sys, time
import numpy as np
import openmm, openmm.unit as u
from yaml import safe_load

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from proteins import PROTEINS
from calvados.sim import Sim
from calvados.cfg import Config, Components

ap = argparse.ArgumentParser()
ap.add_argument('protein'); ap.add_argument('version', type=int)
ap.add_argument('--time-ns', type=float, default=1000.0); ap.add_argument('--equil-ns', type=float, default=20.0)
ap.add_argument('--threads', type=int, default=1); ap.add_argument('--out', default=os.path.join(here, 'ref'))
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
a.out = os.path.abspath(a.out)

p = PROTEINS[a.protein]
name = f'{a.protein}_C{a.version}'
work = os.path.join(a.out, name + '_pkg'); os.makedirs(work, exist_ok=True)
N = len(p['fasta'])
L = (N - 1) * 0.38 + 4.0                                                    # nm
with open(os.path.join(work, 'seq.fasta'), 'w') as f:
    f.write(f'>{name}\n{p["fasta"]}\n')
fres = os.path.join(here, '..', 'data', f'residues_CALVADOS{a.version}.csv')
cfg = Config(sysname=name, box=[L, L, L], temp=p['temp'], ionic=p['ionic'], pH=p['pH'], topol='center',
             wfreq=1000, steps=1000, platform='CPU', threads=a.threads, restart=None, verbose=False,
             cutoff_lj=4.0 if a.version == 1 else 2.0, cutoff_yu=4.0)
cmp = Components(molecule_type='protein', nmol=1, restraint=False, charge_termini='both',
                 fresidues=os.path.abspath(fres), ffasta=os.path.join(work, 'seq.fasta'))
cmp.add(name=name)
cfg.write(work, name='config.yaml'); cmp.write(work, name='components.yaml')
cwd = os.getcwd(); os.chdir(work)
sim = Sim(work, safe_load(open('config.yaml')), safe_load(open('components.yaml')))
sim.build_system()
os.chdir(cwd)

m = np.array([sim.system.getParticleMass(i).value_in_unit(u.dalton) for i in range(N)])   # includes termini
dt = 0.01                                                                   # ps
integ = openmm.LangevinMiddleIntegrator(p['temp'] * u.kelvin, 0.01 / u.picosecond, dt * u.picosecond)
integ.setRandomNumberSeed(a.seed)
ctx = openmm.Context(sim.system, integ, openmm.Platform.getPlatformByName('CPU'), {'Threads': str(a.threads)})
ctx.setPositions(np.array(sim.pos) * u.nanometer)
ctx.setVelocitiesToTemperature(p['temp'] * u.kelvin, a.seed)
openmm.LocalEnergyMinimizer.minimize(ctx)
nout = 1000                                                                 # 10 ps
integ.step(int(round(a.equil_ns * 1000 / dt)))
nblocks = int(round(a.time_ns * 1000 / dt / nout))
t0 = time.time()
with open(os.path.join(a.out, name + '.rg'), 'w') as f:
    f.write(f'# {name}: {p["label"]}, N={N}, T={p["temp"]} K, I={p["ionic"]} M, pH={p["pH"]}, box {L:.2f} nm, '
            f'official CALVADOS package\n# time/ns Rg_mass/nm Rg_unweighted/nm\n')
    for k in range(nblocks):
        integ.step(nout)
        x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)  # not wrapped
        cm = (m[:, None] * x).sum(0) / m.sum()
        rgm = np.sqrt((m * ((x - cm) ** 2).sum(1)).sum() / m.sum())
        rgu = np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean())
        f.write(f'{(k + 1) * nout * dt / 1000:.2f} {rgm:.5f} {rgu:.5f}\n')
        if k % 1000 == 999:
            f.flush()
print(f'{name}: {a.time_ns} ns in {time.time() - t0:.0f} s')
