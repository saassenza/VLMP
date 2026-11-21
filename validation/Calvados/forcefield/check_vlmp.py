#!/usr/bin/env python3
"""Compare a VLMP/UAMMD-structured Calvados input with the official CALVADOS package.

    ~/.local/opt/mamba-root/envs/pytools/bin/python -I check_vlmp.py OUT [case ...]

For each case, reads cases/<name>/OUT/simulationSets/simulationSet_0/simulationSet_0.json and
recomputes energy and forces of every term with the formulas of the UAMMD-structured kernels:
  Bond2/Harmonic, HarmonicCommon_K_r0   E = 1/2 K (r-r0)^2
  NonBonded/SplitLennardJones           r <  2^(1/6) s: 4 er [(s/r)^12-(s/r)^6] + er - ea
                                        r >= 2^(1/6) s: 4 ea [(s/r)^12-(s/r)^6],  ea = lambda_ij*epsilon_a
                                        cut at "cutOff" (all pairs) or sigma_ij*"cutOffFactor"; no shift
  NonBonded/DebyeHuckel                 E = ELECOEF qi qj exp(-r/lD)/(eps_r r), ELECOEF = 332.0716;
                                        cut at "cutOff" or cutOffFactor*lD; no shift
  exclusions from the "nl" lists; charges = per-particle state "charge" if present, else type charge;
then compares, at cases/<name>/eval_positions.dat (periodic box of the case):
  - topology with ref_topology.json: masses, charges, bonds (pairs, r0, K), elastic network
    (pairs, r0, K), excluded pairs
  - Go restraints (Bond2/LennardJonesType3) and scaled AH (Bond2/LennardJonesType1 + Bond2/WCA groups) and
    Yukawa (Bond2/DebyeHuckel) pairs and parameters with the package's lists
  - forces with ref.npz (OpenMM, Reference platform): max |F_uammd - F_calvados| and relative norm
  - energies: CALVADOS shifts AH and Yukawa at their cutoffs; UAMMD does not. The UAMMD energy is
    given raw and with the CALVADOS shift added (sum over pairs inside the cutoff of -U_ij(rc)).
Exit status 1 if any check fails.
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import cases as C

ELECOEF = 332.0716
TOL_F_REL = 1e-4        # relative force error (norm of difference / norm of reference force)
TOL_TOPO = 1e-6


def load(f):
    d = json.load(open(f))
    ff = d['topology']['forceField']
    st = d['state']; lab = st['labels']
    rows = sorted(st['data'], key=lambda r: r[0])
    tlab = d['global']['types']['labels']
    types = {r[tlab.index('name')]: r for r in d['global']['types']['data']}
    sl = d['topology']['structure']['labels']
    tname = [r[sl.index('type')] for r in sorted(d['topology']['structure']['data'], key=lambda r: r[0])]
    N = len(rows)
    q = np.array([r[lab.index('charge')] for r in rows]) if 'charge' in lab else \
        np.array([types[t][tlab.index('charge')] for t in tname])
    m = np.array([r[lab.index('mass')] for r in rows]) if 'mass' in lab else \
        np.array([types[t][tlab.index('mass')] for t in tname])
    return d, ff, N, tname, q, m


def bonded(ff, key, N):
    if key not in ff:
        return np.zeros((0, 4))
    L = ff[key]['labels']; P = ff[key]['parameters']
    out = []
    for r in ff[key]['data']:
        K = r[L.index('K')] if 'K' in L else P['K']
        r0 = r[L.index('r0')] if 'r0' in L else P['r0']
        out.append([r[L.index('id_i')], r[L.index('id_j')], r0, K])
    return np.array(out, float)


def bond_terms(B, X, mic):
    F = np.zeros_like(X)
    if len(B) == 0:
        return 0.0, F
    i = B[:, 0].astype(int); j = B[:, 1].astype(int)
    v = mic(X[j] - X[i]); r = np.linalg.norm(v, axis=1)
    dr = r - B[:, 2]
    f = (B[:, 3] * dr / r)[:, None] * v                   # force on i (towards j if stretched)
    np.add.at(F, i, f); np.add.at(F, j, -f)
    return float(np.sum(0.5 * B[:, 3] * dr ** 2)), F


def pair_terms(ff, prefix_types, X, mic, fn):
    """Sum energy/force of Bond2 entries whose type is in prefix_types; fn(entry, rows) -> (i, j, U(r), dU/dr(r))."""
    E, F = 0.0, np.zeros_like(X)
    for key, ent in ff.items():
        if ent['type'][0] != 'Bond2' or ent['type'][1] not in prefix_types or not key.startswith(prefix_types[ent['type'][1]]):
            continue
        L = ent['labels']; rows = ent['data']
        if not rows:
            continue
        i = np.array([r[L.index('id_i')] for r in rows]); j = np.array([r[L.index('id_j')] for r in rows])
        v = mic(X[j] - X[i]); r = np.linalg.norm(v, axis=1)
        e, dudr = fn(ent, rows, r)
        E += float(np.sum(e))
        f = (dudr / r)[:, None] * v                       # force on i
        np.add.at(F, i, f); np.add.at(F, j, -f)
    return E, F


def col(ent, rows, name):
    return np.array([r[ent['labels'].index(name)] for r in rows], float)


def lj3(ent, rows, r):                                    # Bond2/LennardJonesType3: eps [5 (s/r)^12 - 6 (s/r)^10]
    eps, s = col(ent, rows, 'epsilon'), col(ent, rows, 'sigma')
    return eps * (5 * (s / r) ** 12 - 6 * (s / r) ** 10), eps * (-60 * (s / r) ** 12 + 60 * (s / r) ** 10) / r


def lj1(ent, rows, r):                                    # Bond2/LennardJonesType1: 4 eps [(s/r)^12 - (s/r)^6]
    eps, s = col(ent, rows, 'epsilon'), col(ent, rows, 'sigma')
    return 4 * eps * ((s / r) ** 12 - (s / r) ** 6), 4 * eps * (-12 * (s / r) ** 12 + 6 * (s / r) ** 6) / r


def wca(ent, rows, r):                                    # Bond2/WCA (common eps, sigma): 4 eps[...] + eps, r < 2^(1/6) s
    eps, s = ent['parameters']['epsilon'], ent['parameters']['sigma']
    m = r < s * 2 ** (1 / 6)
    return (np.where(m, 4 * eps * ((s / r) ** 12 - (s / r) ** 6) + eps, 0),
            np.where(m, 4 * eps * (-12 * (s / r) ** 12 + 6 * (s / r) ** 6) / r, 0))


def dhb(ent, rows, r):                                    # Bond2/DebyeHuckel
    qq, er, lD, rc = (col(ent, rows, k) for k in ('chgProduct', 'dielectricConstant', 'debyeLength', 'cutOff'))
    e = np.where(r < rc, ELECOEF * qq * np.exp(-r / lD) / (er * r), 0)
    return e, -e * (1 / r + 1 / lD)


def main(out, only):
    ok = True
    for c in C.CASES:
        if only and c['name'] not in only:
            continue
        d_ = os.path.join(here, 'cases', c['name'])
        f = os.path.join(d_, out, 'simulationSets', 'simulationSet_0', 'simulationSet_0.json')
        if not os.path.exists(f):
            print(f'{c["name"]}: no input {f}'); ok = False; continue
        d, ff, N, tname, q, m = load(f)
        ref = np.load(os.path.join(d_, 'ref.npz'))
        topo = json.load(open(os.path.join(d_, 'ref_topology.json')))
        X = np.loadtxt(os.path.join(d_, 'eval_positions.dat'))
        box = np.array(c['box'])
        mic = lambda v: v - box * np.round(v / box)
        print(f'=== {c["name"]} (CALVADOS {c["version"]}, {N} beads, T {c["T"]} K, I {c["I"]} mM, pH {c["pH"]})')
        res = []

        # ---------------- topology
        def chk(name, good, info=''):
            nonlocal ok
            res.append((name, good)); ok &= bool(good)
            print(f'  [{"OK" if good else "FAIL"}] {name} {info}')
        chk('masses', np.allclose(m, topo['mass'], atol=1e-6), f'(max diff {np.abs(m - np.array(topo["mass"])).max():.2e} Da)')
        chk('charges', np.allclose(q, topo['q'], atol=1e-9), f'(max diff {np.abs(q - np.array(topo["q"])).max():.2e} e, total {q.sum():+.4f})')
        Bv = bonded(ff, 'bonds', N); Ev = bonded(ff, 'ENM', N)
        def as_dict(A):
            return {(int(min(a[0], a[1])), int(max(a[0], a[1]))): (a[2], a[3]) for a in A}
        for nm, A, R in (('bonds', Bv, topo['bonds']), ('elastic network', Ev, topo['restraints'])):
            a, b = as_dict(A), as_dict(R)
            same = set(a) == set(b)
            dr0 = max([abs(a[k][0] - b[k][0]) for k in a if k in b] or [0])
            dK = max([abs(a[k][1] - b[k][1]) / b[k][1] for k in a if k in b] or [0])
            chk(nm, same and dr0 < 1e-4 and dK < 1e-9,
                f'({len(a)} vs {len(b)} pairs, {len(set(a) ^ set(b))} differ; max |dr0| {dr0:.1e} A, max rel dK {dK:.1e})')
        if 'go' in topo:
            g = {(r[0], r[1]): (r[2], r[3]) for r in topo['go']}
            L = ff['Go']['labels']
            v_ = {(r[L.index('id_i')], r[L.index('id_j')]): (r[L.index('sigma')], r[L.index('epsilon')]) for r in ff['Go']['data']}
            same = set(g) == set(v_)
            dd = max([max(abs(v_[k][0] - g[k][0]), abs(v_[k][1] - g[k][1]) / g[k][1]) for k in v_ if k in g] or [0])
            chk('Go restraints', same and dd < 1e-4, f'({len(v_)} vs {len(g)} pairs; max |d sigma| / rel |d k| {dd:.1e})')
            eps0 = ff['hydrophobic']['parameters']['epsilon_a']
            att = {(r[0], r[1]): (r[2], r[3]) for r in ff.get('GoScaledAH', {'data': []})['data']}
            rep = {}
            for k_, ent in ff.items():
                if k_.startswith('GoScaledAH_WCA_'):
                    for a, b in ent['data']:
                        rep[(a, b)] = (ent['parameters']['epsilon'], ent['parameters']['sigma'])
            ref_s = {(r[0], r[1]): (r[4] * r[3] * eps0, r[4] * (1 - r[3]) * eps0, r[2]) for r in topo['scLJ']}
            okp = set(att) == set(ref_s) == set(rep)
            dd = max([max(abs(att[k][0] - ref_s[k][0]), abs(rep[k][0] - ref_s[k][1]), abs(att[k][1] - ref_s[k][2]),
                          abs(rep[k][1] - ref_s[k][2])) for k in att if k in ref_s and k in rep] or [0])
            chk('Go scaled AH', okp and dd < 1e-6, f'({len(att)} vs {len(ref_s)} pairs, max param diff {dd:.1e})')
            dhd = {(r[0], r[1]): r[2] for r in ff.get('GoScaledDH', {'data': []})['data']}
            ref_d = {(r[0], r[1]): r[2] * q[r[0]] * q[r[1]] for r in topo['scYU']}
            dd = max([abs(dhd[k] - ref_d[k]) for k in dhd if k in ref_d] or [0])
            chk('Go scaled Yukawa', set(dhd) == set(ref_d) and dd < 1e-6, f'({len(dhd)} vs {len(ref_d)} pairs, max diff {dd:.1e})')
        excl = {i: set(l) for i, l in ff['nl']['data']}
        nexcl = sum(len(s) for s in excl.values()) // 2
        chk('exclusions', nexcl == topo['n_excl_ah'], f'({nexcl} vs {topo["n_excl_ah"]} pairs)')

        # ---------------- non-bonded
        hp = ff['hydrophobic']['parameters']; dh = ff['DH']['parameters']
        pair = {(r[0], r[1]): (r[2], r[3]) for r in ff['hydrophobic']['data']}
        lD, epsr = dh['debyeLength'], dh['dielectricConstant']
        sig_all = np.array([s for _, s in pair.values()])
        rc_dh = dh['cutOff'] if 'cutOff' in dh else dh['cutOffFactor'] * lD
        rc_lj_max = hp['cutOff'] if 'cutOff' in hp else hp['cutOffFactor'] * sig_all.max()
        t = cKDTree(np.mod(X, box), boxsize=box)
        P = t.query_pairs(max(rc_dh, rc_lj_max), output_type='ndarray')
        P = P[np.array([b not in excl[a] for a, b in P])]
        v = mic(X[P[:, 1]] - X[P[:, 0]]); r = np.linalg.norm(v, axis=1)
        lam = np.array([pair[(tname[a], tname[b])][0] for a, b in P])
        sig = np.array([pair[(tname[a], tname[b])][1] for a, b in P])
        er, ea = hp['epsilon_r'], hp['epsilon_a'] * lam
        rc = np.full_like(r, hp['cutOff']) if 'cutOff' in hp else sig * hp['cutOffFactor']
        inside = r <= rc
        sr6 = (sig / r) ** 6
        inner = r < sig * 2 ** (1 / 6)
        e_ah = np.where(inner, 4 * er * (sr6 ** 2 - sr6) + er - ea, 4 * ea * (sr6 ** 2 - sr6))
        dudr = np.where(inner, er, ea) * 4 * (-12 * sr6 ** 2 + 6 * sr6) / r
        shift_ah = -4 * ea * ((sig / rc) ** 12 - (sig / rc) ** 6)
        E_ah = float(np.sum(e_ah[inside])); E_ah_s = float(np.sum((e_ah + shift_ah)[inside]))
        F_ah = np.zeros_like(X); fp = np.where(inside, dudr / r, 0)[:, None] * v   # force on i = dU/dr * (xj-xi)/r
        np.add.at(F_ah, P[:, 0], fp); np.add.at(F_ah, P[:, 1], -fp)
        qq = q[P[:, 0]] * q[P[:, 1]]
        e_dh = ELECOEF * qq * np.exp(-r / lD) / (epsr * r)
        ind = r <= rc_dh
        E_dh = float(np.sum(e_dh[ind]))
        E_dh_s = float(np.sum((e_dh - ELECOEF * qq * np.exp(-rc_dh / lD) / (epsr * rc_dh))[ind]))
        F_dh = np.zeros_like(X); fp = np.where(ind, -e_dh * (1 / r + 1 / lD) / r, 0)[:, None] * v
        np.add.at(F_dh, P[:, 0], fp); np.add.at(F_dh, P[:, 1], -fp)
        E_b, F_b = bond_terms(Bv, X, mic)
        E_e, F_e = bond_terms(Ev, X, mic)

        E_go, F_go = pair_terms(ff, {'LennardJonesType3': 'Go'}, X, mic, lj3)
        E_sa, F_sa = pair_terms(ff, {'LennardJonesType1': 'GoScaledAH'}, X, mic, lj1)
        E_sw, F_sw = pair_terms(ff, {'WCA': 'GoScaledAH_WCA_'}, X, mic, wca)
        E_sd, F_sd = pair_terms(ff, {'DebyeHuckel': 'GoScaledDH'}, X, mic, dhb)
        keys = [k[2:] for k in ref.files if k.startswith('E_')]
        def rk(name):
            m = [k for k in keys if k.split('_', 1)[1] == name]
            return m[0] if m else None
        print(f'  AH cutoff {"%.1f A (all pairs)" % hp["cutOff"] if "cutOff" in hp else "sigma_ij*%.4f" % hp["cutOffFactor"]}, '
              f'DH cutoff {rc_dh:.2f} A, Debye length {lD:.5f} A, eps_r {epsr:.4f}')
        print(f'  {"term":16s} {"E UAMMD":>12s} {"E UAMMD+shift":>14s} {"E CALVADOS":>12s} {"dE(shifted)":>12s} '
              f'{"max|dF|":>10s} {"|dF|/|F|":>10s}')
        rows_ = [('Ashbaugh-Hatch', E_ah, E_ah_s, F_ah, 'AH'), ('Debye-Hueckel', E_dh, E_dh_s, F_dh, 'YU'),
                 ('bonds', E_b, E_b, F_b, 'BONDS'), ('elastic network', E_e, E_e, F_e, 'ENM'),
                 ('Go', E_go, E_go, F_go, 'GO'), ('Go scaled AH', E_sa + E_sw, None, F_sa + F_sw, 'scLJ'),
                 ('Go scaled DH', E_sd, None, F_sd, 'scYU')]
        for nm, E, Es, F, key in rows_:
            k = rk(key)
            if k is None:
                if np.abs(F).max() > 0:
                    print(f'  {nm:16s} present in UAMMD input but not in CALVADOS  [FAIL]'); ok = False
                continue
            Er, Fr = float(ref['E_' + k]), ref['F_' + k]
            dF = np.abs(F - Fr).max()
            nr = np.linalg.norm(Fr)
            rel = np.linalg.norm(F - Fr) / nr if nr > 0 else (0.0 if dF < 1e-12 else np.inf)
            good = rel < TOL_F_REL
            ok &= bool(good)
            es = f'{Es:14.4f}' if Es is not None else f'{"(n.a.)":>14s}'
            de = f'{Es - Er:12.2e}' if Es is not None else f'{"":>12s}'
            print(f'  {nm:16s} {E:12.4f} {es} {Er:12.4f} {de} {dF:10.2e} {rel:10.2e}  [{"OK" if good else "FAIL"}]')
    print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1], sys.argv[2:]) else 1)
