#!/usr/bin/env python3
"""UAMMD-structured inputs of the test cases (cases.py) with VLMP's Calvados model.

    PYTHONPATH=<VLMP repository> ~/.local/opt/mamba-root/envs/pytools/bin/python make_vlmp.py OUT [legacy] [case ...]

OUT    subfolder of cases/<name>/ that receives the simulation set (simulationSet_0.json)
legacy add "legacy": True to the model parameters
old    for the code before 21/11/2026: no new parameter at all (same physics as legacy)
Must not be run with -I (PYTHONPATH selects the VLMP version under test).
"""
import os, sys, glob, json, shutil, contextlib, io
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, '')                                         # VLMP imports ./working_VLMP
import cases as C
import VLMP
from VLMP.utils.units import picosecond2KcalMol_A_time


def pool(c, legacy, d):
    if c['kind'] == 'idp':
        params = dict(sequence=c['seq'] * c['nmol'], coordinates_file=os.path.join(d, 'eval_positions.dat'),
                      bonds_file=os.path.join(d, 'bonds.dat'))
    elif c['kind'] == 'go':
        seq = ''.join(l.split()[1] for l in open(os.path.join(d, 'calvados_pkg', 'seq.txt')))
        params = dict(sequence=seq, coordinates_file=os.path.join(d, 'ref_coordinates.dat'), restraintType='go',
                      pLDDT_file=os.path.join(d, 'plddt.txt' if 'lowconf' in c else 'model.pdb'),
                      pae_file=c['pae'], thresholdDomain=9.0)
    else:
        params = dict(sequence=c['seq'], coordinates_file=os.path.join(d, 'ref_coordinates.dat'),
                      bonds_file=c['bonds'], domains_file=os.path.join(d, 'domains.dat'), thresholdDomain=9.0)
    params.update(ionicStrength=c['I'], pH=c['pH'], version=c['version'])
    if legacy:                                  # legacy None = old code: nothing added
        params['legacy'] = True
    elif 'charge_termini' in c and legacy is not None:
        params['chargeTermini'] = c['charge_termini']
    ps = picosecond2KcalMol_A_time()
    return {'system': [{'type': 'simulationName', 'parameters': {'simulationName': c['name']}}],
            'units': [{'type': 'KcalMol_A'}], 'types': [{'type': 'basic'}],
            'ensemble': [{'type': 'NVT', 'parameters': {'box': c['box'], 'temperature': c['T']}}],
            'integrators': [{'type': 'BBK', 'parameters': {'timeStep': 0.01 * ps, 'frictionConstant': 0.01 / ps,
                                                           'integrationSteps': 1000}}],
            'models': [{'type': 'Calvados', 'parameters': params}],
            'simulationSteps': [{'type': 'info', 'parameters': {'intervalStep': 100}}]}


if __name__ == '__main__':
    out = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in ('legacy', 'old') else None
    legacy = {'legacy': True, 'old': None, None: False}[mode]
    only = sys.argv[3:] if mode else sys.argv[2:]
    for c in C.CASES:
        if only and c['name'] not in only:
            continue
        d = os.path.join(here, 'cases', c['name'])
        if c['kind'] != 'idp' and not os.path.exists(os.path.join(d, 'ref_coordinates.dat')):
            print(c['name'], ': run ref_calvados.py first'); continue
        w = os.path.join(d, out)
        shutil.rmtree(w, ignore_errors=True); os.makedirs(w)
        cwd = os.getcwd(); os.chdir(w)
        try:
            v = VLMP.VLMP('working_VLMP')
            v.loadSimulationPool([pool(c, legacy, d)])
            v.distributeSimulationPool('none')
            v.setUpSimulation('.')
        finally:
            os.chdir(cwd)
        f = glob.glob(os.path.join(w, 'simulationSets', '*', '*.json'))
        print(c['name'], '->', os.path.relpath(f[0], here) if f else 'NO OUTPUT', flush=True)
