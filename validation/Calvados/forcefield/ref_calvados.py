#!/usr/bin/env python3
"""Reference energies and forces from the official CALVADOS package (KULL-Centre, v0.9.1, OpenMM).

Run with the 'calvados' micromamba env:
    ~/.local/opt/mamba-root/envs/calvados/bin/python -I ref_calvados.py
For every test case (cases.py) it builds the system with the package, evaluates energy and forces
of each force (OpenMM Reference platform, double precision) at the positions of the case, and writes
cases/<name>/ref.npz (Angstrom, kcal/mol, kcal/mol/A) and ref_topology.json (charges, masses, bonds,
restraints as built by the package).
"""
import json, os, sys, shutil
import numpy as np
import openmm, openmm.unit as u
from yaml import safe_load

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import cases as C
from calvados.sim import Sim
from calvados.cfg import Config, Components



def add_phospho(f, pH):
    """Append pSer (B) and pThr (O) rows (pCALVADOS2, charge at this pH as in examples/single_pIDR)."""
    lines = open(f).read().splitlines()
    hdr = lines[0].split(',')
    for three, p in C.PHOSPHO.items():
        row = dict(one=p['one'], three=three, MW=p['MW'], lambdas=p['lam'], sigmas=p['sig'],
                   q=-1 - 1 / (1 + 10 ** (p['pKa'] - pH)), bondlength=0.38)
        lines.append(','.join(repr(row[h]) if not isinstance(row[h], str) else row[h] for h in hdr))
    open(f, 'w').write('\n'.join(lines) + '\n')


def residues_file(version, work):
    """Residue table of a version (authors' files in ../data, see data/README.md), copied into the work folder."""
    f = os.path.join(work, f'residues_C{version}.csv')
    shutil.copy(C.RESIDUES[version], f)
    return f


def build(case, work):
    os.makedirs(work, exist_ok=True)
    fres = residues_file(case['version'], work)
    if any(x in case.get('seq', '') for x in 'BO'):
        add_phospho(fres, case['pH'])
    config = dict(sysname=case['name'], box=[b / 10. for b in case['box']], temp=case['T'], ionic=case['I'] / 1000.,
                  pH=case['pH'], topol='center', wfreq=1000, steps=1000, platform='CPU', threads=1,
                  restart=None, verbose=False, cutoff_lj=case['rc_lj'] / 10., cutoff_yu=4.0)
    defaults = dict(molecule_type='protein', nmol=1, charge_termini=case.get('charge_termini', 'both'),
                    fresidues=fres, restraint=False)
    if case['kind'] == 'idp':
        fasta = os.path.join(work, 'seq.fasta')
        with open(fasta, 'w') as f:
            f.write(f'>{case["name"]}\n{case["seq"]}\n')
        defaults.update(ffasta=fasta, nmol=case['nmol'], restraint=False)
        config['topol'] = 'random'
    elif case['kind'] == 'go':                                  # AlphaFold model, Go restraints
        shutil.copy(os.path.join(here, 'cases', case['name'], 'model.pdb'), os.path.join(work, case['name'] + '.pdb'))
        shutil.copy(case['pae'], os.path.join(work, case['name'] + '.json'))
        defaults.update(restraint=True, restraint_type='go', use_com=True, colabfold=0, k_go=15.,
                        cutoff_restr=0.9, pdb_folder=work)
    else:                                                       # folded/multidomain from a structure
        shutil.copy(case['pdb'], os.path.join(work, case['name'] + '.pdb'))
        with open(os.path.join(work, 'domains.yaml'), 'w') as f:
            f.write(f'{case["name"]}:\n')
            for dom in case['domains_1based']:                  # one item per domain, each a list of ranges
                f.write(' - [' + ', '.join(f'[{a},{b}]' for a, b in dom) + ']\n')
        defaults.update(restraint=True, restraint_type='harmonic', use_com=True, k_harmonic=700.,
                        cutoff_restr=0.9, pdb_folder=work, fdomains=os.path.join(work, 'domains.yaml'))
    cfg = Config(**config); cmp = Components(**defaults); cmp.add(name=case['name'])
    cfg.write(work, name='config.yaml'); cmp.write(work, name='components.yaml')
    config_d = safe_load(open(os.path.join(work, 'config.yaml')))
    comp_d = safe_load(open(os.path.join(work, 'components.yaml')))
    cwd = os.getcwd(); os.chdir(work)
    sim = Sim(work, config_d, comp_d)
    sim.build_system()
    os.chdir(cwd)
    comp = sim.components[0]                                    # names used by check_vlmp.py
    comp.hb.setName('BONDS')
    if getattr(comp, 'cs', None) is not None:
        comp.cs.setName('GO' if case['kind'] == 'go' else 'ENM')
    if case['kind'] == 'go':
        comp.scLJ.setName('scLJ'); comp.scYU.setName('scYU')
    return sim


def evaluate(sim, X):
    system = sim.system
    names = []
    for k, f in enumerate(system.getForces()):
        f.setForceGroup(k); names.append(f.getName() or f.__class__.__name__)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName('Reference'))
    ctx.setPositions(X / 10.0 * u.nanometer)
    E, F = {}, {}
    for k, n in enumerate(names):
        st = ctx.getState(getEnergy=True, getForces=True, groups={k})
        key = f'{k}_{n}'
        E[key] = st.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
        F[key] = st.getForces(asNumpy=True).value_in_unit(u.kilocalorie_per_mole / u.angstrom)
    return E, F


def topology(sim):
    comp = sim.components[0]
    system = sim.system
    out = {'mass': [system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())]}
    # charges and lambdas from the YU and AH forces (per particle parameters)
    out['q'] = [sim.yu.getParticleParameters(i)[0] for i in range(sim.yu.getNumParticles())]
    out['bonds'] = []
    for b in range(comp.hb.getNumBonds()):                      # chain bonds
        i, j, r0, k = comp.hb.getBondParameters(b)
        out['bonds'].append([i, j, r0.value_in_unit(u.angstrom), k.value_in_unit(u.kilocalorie_per_mole / u.angstrom**2)])
    out['restraints'] = []
    if isinstance(getattr(comp, 'cs', None), openmm.HarmonicBondForce):   # elastic network
        for b in range(comp.cs.getNumBonds()):
            i, j, r0, k = comp.cs.getBondParameters(b)
            out['restraints'].append([i, j, r0.value_in_unit(u.angstrom), k.value_in_unit(u.kilocalorie_per_mole / u.angstrom**2)])
    elif getattr(comp, 'cs', None) is not None:                 # Go: [s (nm), k (kJ/mol)] -> A, kcal/mol
        out['go'] = []
        for b in range(comp.cs.getNumBonds()):
            i, j, p = comp.cs.getBondParameters(b)
            out['go'].append([i, j, p[0] * 10.0, p[1] / 4.184])
        out['scLJ'] = [[r[0] - 1, r[1] - 1, r[2] * 10.0, r[3], r[4]] for r in comp.scLJ_pairlist]   # i, j, sigma, lambda, n
        out['scYU'] = [[r[0] - 1, r[1] - 1, r[2]] for r in comp.scYU_pairlist]                      # i, j, n
    out['n_excl_ah'] = sim.ah.getNumExclusions()
    out['eps_yu_kJ_nm'] = sim.eps_yu; out['k_yu_per_nm'] = sim.k_yu
    return out


if __name__ == '__main__':
    only = sys.argv[1:]
    for case in C.CASES:
        if only and case['name'] not in only:
            continue
        d = os.path.join(here, 'cases', case['name'])
        sim = build(case, os.path.join(d, 'calvados_pkg'))
        if case['kind'] == 'go':                                # package COM beads (+ noise), pLDDT per residue
            with open(os.path.join(d, 'calvados_pkg', 'seq.txt'), 'w') as f:      # sequence read from the PDB
                f.writelines(f'{i} {a}\n' for i, a in enumerate(sim.components[0].seq))
            xinit = np.asarray(sim.components[0].xinit) * 10.0
            np.savetxt(os.path.join(d, 'ref_coordinates.dat'), xinit, fmt='%.6f')
            np.savetxt(os.path.join(d, 'plddt.txt'), np.diag(sim.components[0].bfac_map) * 100.0, fmt='%.4f')
            X = xinit + np.array(case['box']) / 2 + np.random.default_rng(5).normal(scale=0.4, size=xinit.shape)
            np.savetxt(os.path.join(d, 'eval_positions.dat'), X, fmt='%.6f')
        X = np.loadtxt(os.path.join(d, 'eval_positions.dat'))
        assert len(X) == sim.system.getNumParticles(), (len(X), sim.system.getNumParticles())
        E, F = evaluate(sim, X)
        np.savez(os.path.join(d, 'ref.npz'), X=X, **{'E_' + k: v for k, v in E.items()}, **{'F_' + k: v for k, v in F.items()})
        json.dump(topology(sim), open(os.path.join(d, 'ref_topology.json'), 'w'))
        if case['kind'] == 'folded':                            # package reference structure (COM beads), A
            np.savetxt(os.path.join(d, 'ref_coordinates.dat'), np.asarray(sim.components[0].xinit) * 10.0, fmt='%.6f')
        print(case['name'], {k: round(v, 4) for k, v in E.items()}, flush=True)
