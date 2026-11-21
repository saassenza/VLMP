# Data used by the validation tests

| File | Source |
|---|---|
| `residues_CALVADOS1.csv` | CALVADOS 1 λ: column `M1` of `2021/CG-IDPs-Tesei-et-al/residues.csv` in github.com/KULL-Centre/papers (CC-BY-4.0; Tesei et al., PNAS 118, e2111696118, 2021); other columns as in `residues_CALVADOS2.csv` |
| `residues_CALVADOS2.csv` | `calvados/data/residues.csv` of the CALVADOS package v0.9.1 (github.com/KULL-Centre/CALVADOS, GPL-3.0; full precision, unlike the 12-decimal copies in its examples) |
| `residues_CALVADOS3.csv` | `examples/single_MDP/input/residues_CALVADOS3.csv` of the CALVADOS repository (GPL-3.0) |
| `AF-P00698/AF-P00698.pdb`, `.json` | AlphaFold DB model and PAE of hen egg-white lysozyme (UniProt P00698), as in `examples/single_AF_CALVADOS/input` of the CALVADOS repository; AlphaFold DB data are CC-BY-4.0 (Jumper et al. 2021; Varadi et al. 2022) |
| `../rg/published_rg.csv` | radii of gyration recomputed from the authors' Rg time series (see `rg/published_rg.py`): `2022/CG-cutoffs-Tesei-et-al/SC/{M1_40,05_24_20}/1_init_proteinsRgs.pkl` of github.com/KULL-Centre/papers (Tesei & Lindorff-Larsen, Open Res. Europe 2, 94, 2022; data CC-BY-4.0, Zenodo 10.5281/zenodo.7437501) and `data/{CALVADOS2CA_2.0_0.05_1_validate,IDPs_MDPsCOM_2.2_0.08_2_validate}/<protein>/<cycle>/Rg_traj.npy` of github.com/KULL-Centre/_2024_Cao_CALVADOSCOM (Cao et al., Protein Sci. 33, e5172, 2024; MIT licence) |

Columns of the residue tables: three, one, MW (Da), lambdas, sigmas (nm), q (e), bondlength (nm).
