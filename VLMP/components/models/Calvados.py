import sys, os

import copy

import logging

import numpy as np

from VLMP.components.models import modelBase

from pyGrained.utils.data import getData
import re

# pH used when it is not given, and for the charges written in the types (see "Set up types")
DEFAULT_PH = 7.4

class Calvados(modelBase):
    """
    Component name: Calvados
    Component type: model

    Author: Salvatore Assenza
    Date: 14/03/2024 (exact CALVADOS implementation: 21/11/2026)

    One-bead-per-residue model for intrinsically disordered and multidomain proteins (CALVADOS).

    References:
      CALVADOS 1: Tesei et al., PNAS 118, e2111696118 (2021)
      CALVADOS 2: Tesei & Lindorff-Larsen, Open Res. Europe 2, 94 (2022)
      CALVADOS 3: Cao et al., Protein Sci. 33, e5172 (2024), http://dx.doi.org/10.1002/pro.5172
      Reference implementation: github.com/KULL-Centre/CALVADOS (v0.9.1: calvados/components.py,
      interactions.py, sequence.py)

    By default the model reproduces the reference implementation (forces identical; see "energy
    shifts" below):
      - Ashbaugh-Hatch (NonBonded/SplitLennardJones): epsilon = 0.2 kcal/mol, lambda_ij and sigma_ij
        arithmetic means, the same cutoff for ALL pairs ("cutOff" of UAMMD-structured), 2.0 nm for
        CALVADOS 2 and 3, 4.0 nm for CALVADOS 1.
      - Debye-Hueckel (NonBonded/DebyeHuckel): cutoff 4.0 nm for all pairs; relative permittivity of
        water as a function of T and Debye length from the constants of the reference implementation
        (interactions.genParamsDH); His charge 1/(1+10^(pH-6)).
      - Charged termini (CALVADOS charge_termini="both"): +1 e and +2 Da on the first bead of each
        chain, -1 e and +16 Da on the last one. Chains = runs of consecutive bonded beads (bonds file).
        Written as per-particle "charge" and "mass" in the state. Residue masses = MW of the CALVADOS
        residue tables.
      - Bonds: harmonic, K = 8033 kJ/mol/nm^2, r0 = 0.38 nm; if at least one of the two beads belongs to
        a domain, r0 = their distance in the coordinates file (calc_bondlength).
      - Domains: elastic network, K = 700 kJ/mol/nm^2, between beads of the same domain closer than
        thresholdDomain (0.9 nm) in the coordinates file, with |i-j| >= 2 (add_restraints).
      - Bonded and restrained pairs are excluded from the non-bonded terms.
      - Energy conventions: E = 1/2 K (r - r0)^2 (as OpenMM); kcal = 4.184 kJ.
    Go restraints (restraintType "go", AF-CALVADOS: CALVADOS components.py calc_go_scale,
    add_restraints, calc_bondlength; bioRxiv 10.1101/2025.10.19.683306) instead of domains + elastic
    network, from an AlphaFold model (pLDDT per residue and PAE matrix):
      scale_ij = S(goPlddtWidth*(min(pLDDT_i,pLDDT_j)/100 - goPlddtShift)) * S(-goPaeWidth*(PAE_ij - goPaeShift)),
      S = logistic function, PAE symmetrised; n_ij = S(-80*(scale_ij - 0.1)).
      - pairs |i-j| >= 2 with reference distance d_ij <= thresholdDomain and scale_ij >= 0.05:
        E = k_ij [5 (d_ij/r)^12 - 6 (d_ij/r)^10], k_ij = kGo*scale_ij (Bond2/LennardJonesType3),
        excluded from the non-bonded terms;
      - if moreover scale_ij < 0.15, the pair keeps n_ij times its Ashbaugh-Hatch and Yukawa terms,
        without cutoff (as the CustomBondForce of CALVADOS): AH = Bond2/LennardJonesType1 with
        epsilon n*lambda_ij*0.2 plus Bond2/WCA with epsilon n*(1-lambda_ij)*0.2 (one WCA entry per
        distinct epsilon, sigma: exact but one interactor per entry, slower when there are many; a
        dedicated UAMMD-structured potential is planned), Yukawa = Bond2/DebyeHuckel with charge product
        n*q_i*q_j;
      - bond r0: 3.8 A if scale < 0.05, d_ij if scale > 0.15, n*3.8 + (1-n)*d_ij in between.
    Phosphorylated residues (pCALVADOS2, examples/single_pIDR of the CALVADOS repository; Rauh et al.,
    bioRxiv 10.1101/2025.03.19.644261): one-letter codes 'B' (pSer, SEP: lambda 0.0925, sigma 6.01 A,
    MW 165.04, pKa 6.01) and 'O' (pThr, TPO: lambda 0.0013, sigma 6.35 A, MW 179.07, pKa 6.3), charge
    -1 - 1/(1+10^(pKa-pH)). Parametrised with CALVADOS 2 (accepted with version 3 with a warning).
    Energy shifts: the reference implementation shifts the Ashbaugh-Hatch and Yukawa energies so that
    they vanish at the cutoff. UAMMD-structured does not: every pair inside the cutoff differs from
    CALVADOS by a constant, so FORCES (and dynamics) ARE IDENTICAL, while the potential energy differs
    by sum_pairs(r<rc) [-U_ij(rc)].

    Parameters (lengths in Angstrom):
      sequence (required)      one-letter sequence of all beads; 'Z' = neutral, non-sticky bead
      version                  1, 2 or 3 (default 3)
      ionicStrength            mM (default 150)
      pH                       (default 7.4). Simulations with different pH can be in the same simulation set
                               (not with legacy)
      coordinates_file         reference coordinates (one bead per line, x y z)
      bonds_file               chain connectivity: lines "i-j" (range: i..j bonded consecutively)
                               or "i j" (single bond); 0-based. Default: one chain
      domains_file             one line per domain: indices and/or ranges "i-j" (inclusive)
      thresholdDomain          elastic-network (or Go) distance cutoff (default 9.0)
      restraintType            "harmonic" (default: domains + elastic network) or "go"
      pLDDT_file               (go) pLDDT of every bead: AlphaFold PDB (mean B-factor of each residue,
                               residues in file order) or text file (one value per line, 0-100)
      pae_file                 (go) AlphaFold PAE JSON (EBI or ColabFold format), N x N, in A
      kGo                      (go) Go strength, kcal/mol (default 15 kJ/mol = 3.585 kcal/mol)
      goPlddtShift, goPlddtWidth, goPaeShift, goPaeWidth
                               (go) logistic parameters (default 0.8, 50, 3.0 A, 1.5 1/A)
      interfaces_file_A/_B     optional extra harmonic restraints between pairs of sets of beads
      thresholdInterface       (VLMP extension, not in CALVADOS; default 9.0)
      chargeTermini            "both" (default), "N", "C" or "none"
      cutOffLJ                 Ashbaugh-Hatch cutoff (default 20.0; 40.0 for version 1)
      cutOffDH                 Debye-Hueckel cutoff (default 40.0)
      cutOffFactorLJ           if given, the AH cutoff is sigma_ij*cutOffFactorLJ (per pair) instead
                               of cutOffLJ (kept to reproduce earlier inputs)
      legacy                   True: the model as it was before 21/11/2026 (same output as before:
                               per-pair AH cutoff 22 A * sigma_ij/sigma_max, r0 = 3.8 A for all
                               bonds, elastic network also between i and i+1, no terminal charges,
                               rounded constants). Default False
      calvadosStrict           deprecated (from a local patch): True = default behaviour,
                               False = legacy
      absoluteCutOffLJ         deprecated, ignored (the AH cutoff is now always absolute unless
                               cutOffFactorLJ is given)
    """

    reusable = True   # the same parameters always give the same model (see VLMP/utils/modelReuse.py)

    def __init__(self,name,**params):
        super().__init__(_type = self.__class__.__name__,
                         _name= name,
                         availableParameters = {"sequence", "coordinates_file", "bonds_file", "domains_file",
                                                "interfaces_file_A", "interfaces_file_B", "ionicStrength", "pH",
                                                "version", "thresholdInterface", "thresholdDomain",
                                                "chargeTermini", "cutOffLJ", "cutOffDH", "cutOffFactorLJ",
                                                "legacy", "calvadosStrict", "absoluteCutOffLJ",
                                                "restraintType", "pLDDT_file", "pae_file", "kGo",
                                                "goPlddtShift", "goPlddtWidth", "goPaeShift", "goPaeWidth"},
                         requiredParameters  = {"sequence"},
                         definedSelections   = {"particleId"},
                         **params)

        CALVADOS1 = {
            'ALA': {"lambda":0.0011162643859539, "sigma":5.04},  # Alanine
            'ARG': {"lambda":0.7249915947715210, "sigma":6.559999999999999},  # Arginine
            'ASN': {"lambda":0.4383272997027280, "sigma":5.68},  # Asparagine
            'ASP': {"lambda":0.0291821237763497, "sigma":5.579999999999999},  # Aspartic Acid
            'CYS': {"lambda":0.610362354303913, "sigma":5.479999999999999},  # Cysteine
            'GLN': {"lambda":0.3268188050525210, "sigma":6.02},  # Glutamine
            'GLU': {"lambda":0.0061002816086497, "sigma":5.920000000000001},  # Glutamic Acid
            'GLY': {"lambda":0.7012713677972460, "sigma":4.5},  # Glycine
            'HIS': {"lambda":0.4651948082346980, "sigma":6.08},  # Histidine
            'ILE': {"lambda":0.6075268330845270, "sigma":6.18},  # Isoleucine
            'LEU': {"lambda":0.5563020305733200, "sigma":6.18},  # Leucine
            'LYS': {"lambda":0.0586171731586979, "sigma":6.36},  # Lysine
            'MET': {"lambda":0.7458993420826710, "sigma":6.18},  # Methionine
            'PHE': {"lambda":0.9216959832175940, "sigma":6.36},  # Phenylalanine
            'PRO': {"lambda":0.3729641853599350, "sigma":5.559999999999999},  # Proline
            'SER': {"lambda":0.4648570130065610, "sigma":5.18},  # Serine
            'THR': {"lambda":0.5379777613307020, "sigma":5.62},  # Threonine
            'TRP': {"lambda":0.9844235478393930, "sigma":6.779999999999999},  # Tryptophan
            'TYR': {"lambda":0.9950108229594320, "sigma":6.459999999999999},  # Tyrosine
            'VAL': {"lambda":0.4185006852559870, "sigma":5.860000000000001}   # Valine
        }
        sigma_loc = np.mean([CALVADOS1[x]['sigma'] for x in CALVADOS1])
        CALVADOS1['ZZZ'] = {}
        CALVADOS1['ZZZ']['lambda'] = 0.0
        CALVADOS1['ZZZ']['sigma'] = sigma_loc

        CALVADOS2 = {
            'ALA': {"lambda":0.2743297969040348, "sigma":5.04},  # Alanine
            'ARG': {"lambda":0.7307624767517166, "sigma":6.559999999999999},  # Arginine
            'ASN': {"lambda":0.4255859009787713, "sigma":5.68},  # Asparagine
            'ASP': {"lambda":0.0416040480605567, "sigma":5.579999999999999},  # Aspartic Acid
            'CYS': {"lambda":0.5615435099141777, "sigma":5.479999999999999},  # Cysteine
            'GLN': {"lambda":0.3934318551056041, "sigma":6.02},  # Glutamine
            'GLU': {"lambda":0.0006935460962935, "sigma":5.920000000000001},  # Glutamic Acid
            'GLY': {"lambda":0.7058843733666401, "sigma":4.5},  # Glycine
            'HIS': {"lambda":0.4663667290557992, "sigma":6.08},  # Histidine
            'ILE': {"lambda":0.5423623610671892, "sigma":6.18},  # Isoleucine
            'LEU': {"lambda":0.6440005007782226, "sigma":6.18},  # Leucine
            'LYS': {"lambda":0.1790211738990582, "sigma":6.36},  # Lysine
            'MET': {"lambda":0.5308481134337497, "sigma":6.18},  # Methionine
            'PHE': {"lambda":0.8672358982062975, "sigma":6.36},  # Phenylalanine
            'PRO': {"lambda":0.3593126576364644, "sigma":5.559999999999999},  # Proline
            'SER': {"lambda":0.4625416811611541, "sigma":5.18},  # Serine
            'THR': {"lambda":0.3713162976273964, "sigma":5.62},  # Threonine
            'TRP': {"lambda":0.9893764740371644, "sigma":6.779999999999999},  # Tryptophan
            'TYR': {"lambda":0.9774611449343455, "sigma":6.459999999999999},  # Tyrosine
            'VAL': {"lambda":0.2083769608174481, "sigma":5.860000000000001}   # Valine
        }
        sigma_loc = np.mean([CALVADOS2[x]['sigma'] for x in CALVADOS2])
        CALVADOS2['ZZZ'] = {}
        CALVADOS2['ZZZ']['lambda'] = 0.0
        CALVADOS2['ZZZ']['sigma'] = sigma_loc

        CALVADOS3 = {
            'ALA': {"lambda":0.3377244362031627, "sigma":5.04},  # Alanine
            'ARG': {"lambda":0.7407902764839954, "sigma":6.559999999999999},  # Arginine
            'ASN': {"lambda":0.3706962163690402, "sigma":5.68},  # Asparagine
            'ASP': {"lambda":0.092587557536158, "sigma":5.579999999999999},  # Aspartic Acid
            'CYS': {"lambda":0.5922529084601322, "sigma":5.479999999999999},  # Cysteine
            'GLN': {"lambda":0.3143449791669133, "sigma":6.02},  # Glutamine
            'GLU': {"lambda":0.000249590539426, "sigma":5.920000000000001},  # Glutamic Acid
            'GLY': {"lambda":0.7538308115197386, "sigma":4.5},  # Glycine
            'HIS': {"lambda":0.4087176216525476, "sigma":6.08},  # Histidine
            'ILE': {"lambda":0.5130398874425708, "sigma":6.18},  # Isoleucine
            'LEU': {"lambda":0.5548615312993875, "sigma":6.18},  # Leucine
            'LYS': {"lambda":0.1380602542039267, "sigma":6.36},  # Lysine
            'MET': {"lambda":0.5170874160398543, "sigma":6.18},  # Methionine
            'PHE': {"lambda":0.8906449355499866, "sigma":6.36},  # Phenylalanine
            'PRO': {"lambda":0.3469777523519372, "sigma":5.559999999999999},  # Proline
            'SER': {"lambda":0.4473142572693176, "sigma":5.18},  # Serine
            'THR': {"lambda":0.2672387936544146, "sigma":5.62},  # Threonine
            'TRP': {"lambda":1.033450123574512, "sigma":6.779999999999999},  # Tryptophan
            'TYR': {"lambda":0.950628687301107, "sigma":6.459999999999999},  # Tyrosine
            'VAL': {"lambda":0.2936174211771383, "sigma":5.860000000000001}   # Valine
        }
        sigma_loc = np.mean([CALVADOS3[x]['sigma'] for x in CALVADOS3])
        CALVADOS3['ZZZ'] = {}
        CALVADOS3['ZZZ']['lambda'] = 0.0
        CALVADOS3['ZZZ']['sigma'] = sigma_loc

        CALVADOS = {
            1: CALVADOS1,
            2: CALVADOS2,
            3: CALVADOS3
        }

        # Residue masses (Da) of the CALVADOS residue tables (MW column, same for all versions)
        CALVADOS_MW = {'ALA': 71.07, 'ARG': 156.19, 'ASN': 114.1, 'ASP': 115.09, 'CYS': 103.14,
                       'GLN': 128.13, 'GLU': 129.11, 'GLY': 57.05, 'HIS': 137.14, 'ILE': 113.16,
                       'LEU': 113.16, 'LYS': 128.17, 'MET': 131.2, 'PHE': 147.18, 'PRO': 97.12,
                       'SER': 87.08, 'THR': 101.11, 'TRP': 186.22, 'TYR': 163.18, 'VAL': 99.13}

        # Ashbaugh-Hatch cutoff of each version (A)
        CALVADOS_CUTOFF_LJ = {1: 40.0, 2: 20.0, 3: 20.0}

        # Phosphorylated residues (pCALVADOS2): one-letter code, lambda, sigma (A), MW (Da), pKa
        PHOSPHO = {'SEP': {"one": 'B', "lambda": 0.0925, "sigma": 6.01, "MW": 165.04, "pKa": 6.01},  # phosphoserine
                   'TPO': {"one": 'O', "lambda": 0.0013, "sigma": 6.35, "MW": 179.07, "pKa": 6.3}}   # phosphothreonine

        ############################################################

        sequence = params["sequence"]
        ionicStrength = params.get("ionicStrength", 150.0)
        pH = params.get("pH", DEFAULT_PH)
        version = params.get("version", 3)
        coordinates_file = params.get("coordinates_file", None)
        bonds_file = params.get("bonds_file", None)
        domains_file = params.get("domains_file", None)
        interfaces_file_A = params.get("interfaces_file_A", None)
        interfaces_file_B = params.get("interfaces_file_B", None)
        thresholdInterface = params.get("thresholdInterface", 9.0)
        thresholdDomain = params.get("thresholdDomain", 9.0)

        if version not in CALVADOS:
            self.logger.error(f"[Calvados] version must be 1, 2 or 3 (selected: {version})")
            raise Exception("[Calvados] Wrong version")

        legacy = bool(params.get("legacy", False))
        if "calvadosStrict" in params:
            self.logger.warning("[Calvados] 'calvadosStrict' is deprecated: the exact CALVADOS model is now the default "
                                "(calvadosStrict False = 'legacy': True)")
            if "legacy" in params and bool(params["calvadosStrict"]) == legacy:
                self.logger.error("[Calvados] 'calvadosStrict' and 'legacy' are in contradiction")
                raise Exception("[Calvados] Incompatible parameters")
            legacy = not bool(params["calvadosStrict"])
        if "absoluteCutOffLJ" in params:
            self.logger.warning("[Calvados] 'absoluteCutOffLJ' is deprecated and ignored: the Ashbaugh-Hatch cutoff is "
                                "absolute unless 'cutOffFactorLJ' is given")

        goParams = ("pLDDT_file", "pae_file", "kGo", "goPlddtShift", "goPlddtWidth", "goPaeShift", "goPaeWidth")
        if legacy:
            for p in ("chargeTermini", "cutOffLJ", "cutOffDH", "cutOffFactorLJ", "restraintType") + goParams:
                if p in params:
                    self.logger.error(f"[Calvados] Parameter '{p}' cannot be used with the legacy model")
                    raise Exception("[Calvados] Incompatible parameters")

        restraintType = params.get("restraintType", "harmonic")
        if restraintType not in ("harmonic", "go"):
            self.logger.error(f"[Calvados] restraintType must be 'harmonic' or 'go' (selected: {restraintType})")
            raise Exception("[Calvados] Wrong parameter")
        useGo = (restraintType == "go")
        if useGo:
            for p in ("coordinates_file", "pLDDT_file", "pae_file"):
                if params.get(p, None) is None:
                    self.logger.error(f"[Calvados] restraintType 'go' requires '{p}'")
                    raise Exception("[Calvados] Missing parameter")
            if params.get("domains_file", None) is not None:
                self.logger.error("[Calvados] restraintType 'go' does not use domains: remove 'domains_file'")
                raise Exception("[Calvados] Incompatible parameters")
        else:
            for p in goParams:
                if p in params:
                    self.logger.error(f"[Calvados] Parameter '{p}' requires restraintType 'go'")
                    raise Exception("[Calvados] Incompatible parameters")
        kGo          = float(params.get("kGo", 15.0/4.184))          # kcal/mol (CALVADOS k_go = 15 kJ/mol)
        goPlddtShift = float(params.get("goPlddtShift", 0.8))         # CALVADOS bfac_shift
        goPlddtWidth = float(params.get("goPlddtWidth", 50.0))        # CALVADOS bfac_width
        goPaeShift   = float(params.get("goPaeShift", 3.0))           # A (CALVADOS pae_shift 0.3 nm)
        goPaeWidth   = float(params.get("goPaeWidth", 1.5))           # 1/A (CALVADOS pae_width 15 1/nm)

        phosphoInSequence = [p for p in PHOSPHO if PHOSPHO[p]["one"] in sequence]
        if phosphoInSequence:
            if legacy or version == 1:
                self.logger.error("[Calvados] Phosphorylated residues (B, O) are available only with versions 2 and 3 "
                                  "(not legacy)")
                raise Exception("[Calvados] Incompatible parameters")
            if version == 3:
                self.logger.warning("[Calvados] Phosphorylated residues (B, O) were parametrised with CALVADOS 2 "
                                    "(pCALVADOS2); here they are combined with CALVADOS 3")

        chargeTermini = params.get("chargeTermini", "both")
        if chargeTermini not in ("both", "N", "C", "none"):
            self.logger.error(f"[Calvados] chargeTermini must be 'both', 'N', 'C' or 'none' (selected: {chargeTermini})")
            raise Exception("[Calvados] Wrong parameter")

        Tloc = self.getEnsemble().getEnsembleComponent("temperature")
        dielectricConstant = 5321./Tloc + 233.76 - 0.9297*Tloc + 0.1417*1e-2*Tloc*Tloc - 0.8292*1e-6*Tloc*Tloc*Tloc

        r0 = 3.8 ### 0.38 nm
        epsilon = 0.2 ### Kcal/mol
        skin = 4.0 ### 0.4 nm

        if legacy:
            kBT = self.getUnits().getConstant("KBOLTZ")*Tloc
            bjerrumLength = 1.6e-19*1.6e-19/(4*np.pi*8.859e-12*dielectricConstant*kBT)/4186*6.022e23
            debyeLength= 1./np.sqrt(8*np.pi*bjerrumLength*6.022e23*ionicStrength)*1e10

            # Bonded energy parameters
            Kb = 8033./418.6 ### converted from kJ/mol nm^2 to Kcal/mol Ang^2
            KENM = 700./418.6 ### converted from kJ/mol nm^2 to Kcal/mol Ang^2

            # Non-bonded energy parameters
            cutOffLJ = 22.0 ### per-pair cutoff sigma_ij*cutOffLJ/sigma_max
            cutOffDH = 40.0 ### 4 nm
            cutOffFactorLJ = None
            self.logger.info("[Calvados] LEGACY model (as before 21/11/2026)")
        else:
            # constants and expressions of the reference implementation (calvados/interactions.py, genParamsDH)
            GAS_CONSTANT = 8.3145            # J/mol/K
            ELEMENTARY_CHARGE = 1.6021766    # 1e-19 C
            VACUUM_PERMITTIVITY = 8.854188   # 1e-12 F/m
            AVOGADRO_CONSTANT = 6.02214076   # 1e23 1/mol
            thermal_energy = GAS_CONSTANT*Tloc*1e-3                                          # kJ/mol
            bjerrum_nm = (ELEMENTARY_CHARGE**2/(4*np.pi*VACUUM_PERMITTIVITY*dielectricConstant)
                          *AVOGADRO_CONSTANT*1000/thermal_energy)                              # nm
            kappa = np.sqrt(8*np.pi*bjerrum_nm*(ionicStrength/1000.)*AVOGADRO_CONSTANT/10)   # 1/nm (ionicStrength in mM)
            debyeLength = 10.0/kappa                                                          # A

            Kb   = 8033./4.184/100.          # kJ/mol/nm^2 -> kcal/mol/A^2
            KENM = 700./4.184/100.           # kJ/mol/nm^2 -> kcal/mol/A^2

            cutOffLJ = float(params.get("cutOffLJ", CALVADOS_CUTOFF_LJ[version]))
            cutOffDH = float(params.get("cutOffDH", 40.0))
            cutOffFactorLJ = params.get("cutOffFactorLJ", None)
            if cutOffFactorLJ is not None:
                if "cutOffLJ" in params:
                    self.logger.error("[Calvados] Give either 'cutOffLJ' or 'cutOffFactorLJ', not both")
                    raise Exception("[Calvados] Incompatible parameters")
                cutOffFactorLJ = float(cutOffFactorLJ)
            if cutOffLJ <= 0 or cutOffDH <= 0 or (cutOffFactorLJ is not None and cutOffFactorLJ <= 0):
                self.logger.error("[Calvados] Cutoffs must be positive")
                raise Exception("[Calvados] Wrong parameter")

        self.logger.info(f"[Calvados] version {version}, T = {Tloc} K, ionic strength = {ionicStrength} mM, pH = {pH}")
        self.logger.info(f"[Calvados] Kb = {Kb}, KENM = {KENM} kcal/mol/A^2, r0 = {r0} A")
        self.logger.info(f"[Calvados] Dielectric = {dielectricConstant}, Debye length = {debyeLength} A, epsilon = {epsilon}, "
                         f"cutOffLJ = {cutOffLJ}, cutOffDH = {cutOffDH}")

        ############################################################
        ######################  Import files  ######################
        ############################################################
        if domains_file != None:
            if coordinates_file == None:
                self.logger.error(f"[Calvados] If domains are provided, a coordinates file must be also present")
                raise Exception("[Calvados] Coordinates file not provided")

        if interfaces_file_A != None or interfaces_file_B != None:
            if coordinates_file == None:
                self.logger.error(f"[Calvados] If interfaces are provided, a coordinates file must be also present")
                raise Exception("[Calvados] Coordinates file not provided")

        if interfaces_file_A != None and interfaces_file_B == None:
            self.logger.error(f"[Calvados] Either both interfaces files are provided, or none of them")
            raise Exception("[Calvados] Interface file not provided")

        if interfaces_file_A == None and interfaces_file_B != None:
            self.logger.error(f"[Calvados] Either both interfaces files are provided, or none of them")
            raise Exception("[Calvados] Interface file not provided")

        if coordinates_file != None:
            if not os.path.exists(coordinates_file):
                self.logger.error(f"[Calvados] Coordinates file not found (selected: {coordinates_file})")
                raise Exception("[Calvados] File not found")
        if bonds_file != None:
            if not os.path.exists(bonds_file):
                self.logger.error(f"[Calvados] Bonds file not found (selected: {bonds_file})")
                raise Exception("[Calvados] File not found")
        if domains_file != None:
            if not os.path.exists(domains_file):
                self.logger.error(f"[Calvados] Domains file not found (selected: {domains_file})")
                raise Exception("[Calvados] File not found")

        if coordinates_file != None:
            coordinates = np.loadtxt(coordinates_file)
        else:
            coordinates = []
            xloc = 0
            yloc = 0
            floc = 1
            for i in range(len(sequence)):
                coordinates.append([xloc, yloc, 0])
                if floc == 1:
                    xloc += r0
                else:
                    yloc += r0
                floc = 1 - floc

        if len(coordinates) != len(sequence):
            self.logger.error("[Calvados] Number of coordinates ({:d}) does not match sequence length ({:d})".format(len(coordinates), len(sequence)))
            raise Exception("[Calvados] Mismatch between coordinates file and sequence")

        ### import bonds
        bonds = []
        if bonds_file != None:
            with open(bonds_file, 'r') as file:
                lines = file.readlines()
                for iline in range(len(lines)):
                    line = lines[iline]
                    line_form = line.rsplit()
                    if len(line_form) == 1: ### range expected
                        field = line_form[0]
                        is_range = re.search(r'\d+-\d+', field)
                        if is_range:  ## detect presence of range
                            i1 = int(field.rsplit('-')[0])
                            i2 = int(field.rsplit('-')[1])
                            for i in range(i1, i2):
                                bonds.append([i, i+1])
                        else:
                            self.logger.error("[Calvados] Bonds file {:s}, error on line {:d}: with one field is present it is assumed a range to be present, but '-' was not detected".format(bonds_file, iline+1))
                            raise Exception("[Calvados] Wrong format in bonds file")
                    elif len(line_form) == 2: ### single bond expected
                        if re.search(r'\d+-\d+', line_form[0]) or re.search(r'\d+-\d+', line_form[1]):
                            self.logger.error("[Calvados] Bonds file {:s}, error on line {:d}: with two fields present it is assumed a single bond to be listed, but a range was instead detected".format(bonds_file, iline+1))
                            raise Exception("[Calvados] Wrong format in bonds file")
                        bonds.append([int(line_form[0]), int(line_form[1])])
                    else:
                        self.logger.error("[Calvados] Bonds file {:s}, error on line {:d}: invalid input. Only one field is allowed for a range (e.g. 4-7) or two fields for a single bond (e.g. 4 7)".format(bonds_file, iline+1))
                        raise Exception("[Calvados] Wrong format in bonds file")
        else:
            for i in range(0,len(sequence)-1):
                bonds.append([i, i+1])

        ### import domains
        domains = []
        if domains_file != None:
            with open(domains_file, 'r') as file:
                lines = file.readlines()
                for line in lines:
                    line_form = line.rsplit()
                    domain_local = []
                    for field in line_form:
                        is_range = re.search(r'\d+-\d+', field)
                        if is_range:  ## detect presence of range
                            i1 = int(field.rsplit('-')[0])
                            i2 = int(field.rsplit('-')[1])
                            for i in range(i1, i2+1):
                                domain_local.append(i)
                        else:
                            domain_local.append(int(field))
                    domains.append(domain_local)

        ### import interfaces
        interfaces_A = []
        if interfaces_file_A != None:
            with open(interfaces_file_A, 'r') as file:
                lines = file.readlines()
                for line in lines:
                    line_form = line.rsplit()
                    interface_local = []
                    for field in line_form:
                        is_range = re.search(r'\d+-\d+', field)
                        if is_range:  ## detect presence of range
                            i1 = int(field.rsplit('-')[0])
                            i2 = int(field.rsplit('-')[1])
                            for i in range(i1, i2+1):
                                interface_local.append(i)
                        else:
                            interface_local.append(int(field))
                    interfaces_A.append(interface_local)

        interfaces_B = []
        if interfaces_file_B != None:
            with open(interfaces_file_B, 'r') as file:
                lines = file.readlines()
                for line in lines:
                    line_form = line.rsplit()
                    interface_local = []
                    for field in line_form:
                        is_range = re.search(r'\d+-\d+', field)
                        if is_range:  ## detect presence of range
                            i1 = int(field.rsplit('-')[0])
                            i2 = int(field.rsplit('-')[1])
                            for i in range(i1, i2+1):
                                interface_local.append(i)
                        else:
                            interface_local.append(int(field))
                    interfaces_B.append(interface_local)

        if len(interfaces_A) != len(interfaces_B):
            self.logger.error("[Calvados] Interfaces files must have the same length")
            raise Exception("[Calvados] Incompatible interfaces files")

        ############################################################
        ######################  Set up model  ######################
        ############################################################

        units = self.getUnits()

        if units.getName() != "KcalMol_A":
            self.logger.error(f"[Calvados] Units are not set correctly. Please set units to \"KcalMol_A\" (selected: {units.getName()})")
            raise Exception("Not correct units")

        ############################################################
        # Set up types

        names   = getData("aminoacids")
        masses  = getData("aminoacidMasses")
        radii   = getData("aminoacidRadii")
        charges = getData("aminoacidCharges")

        if not legacy:
            masses = dict(CALVADOS_MW)

        # In this model the charge of HIS is dictated by the Henderson-Hasselbach equation with pKa=6
        charges["HIS"] = 1./(1+np.power(10, pH-6.0))

        # CHANGE RADII FOR SURFACE POTENTIAL
        for x in radii:
            radii[x] = 3.0

        #Invert names dict
        aminoacids_3to1 = {v: k for k, v in names.items()}

        ### Add amino acid Z: ZZZ, corresponding to average mass, radius and sigma, zero charge and zero hydrophobicity
        aminoacids_3to1['Z'] = 'ZZZ'
        names['ZZZ'] = 'Z'
        charges['ZZZ'] = 0
        masses['ZZZ'] = np.mean([masses[x] for x in masses])
        radii['ZZZ'] = np.mean([radii[x] for x in radii])

        # Phosphorylated residues: types added only when present in the sequence (other inputs unchanged)
        for p in phosphoInSequence:
            ph = PHOSPHO[p]
            names[p] = ph["one"]
            aminoacids_3to1[ph["one"]] = p
            masses[p]  = ph["MW"]
            charges[p] = -1.0 - 1.0/(1.0 + np.power(10, ph["pKa"] - pH))
            radii[p]   = 3.0
            CALVADOS[version][p] = {"lambda": ph["lambda"], "sigma": ph["sigma"]}
            self.logger.info(f"[Calvados] Phosphorylated residue {p} ({ph['one']}): charge {charges[p]:.4f} at pH {pH}")

        for i,s in enumerate(sequence):
            if s not in aminoacids_3to1:
                self.logger.error(f"[Calvados] Aminoacid {s} (position {i}) not recognized")
                raise Exception("Aminoacid not recognized")

        ############################################################

        # Charges of the residues at the pH of this model (Protein_DNA reads them here, not from the types)
        self.residueCharges = {nm:float(charges[nm]) for nm in names}

        # Charge of the types. In the exact model the simulation uses the charge of each particle (written in the
        # state below), not that of its type. The charges that depend on the pH are therefore written in the types
        # at the default pH, whatever the pH of the model: the types are then the same at any pH, and simulations
        # with different pH can be in the same simulation set. In the legacy model the types are the only place
        # with the charges, so they have the pH of the model.
        typeCharges = dict(charges)
        if not legacy:
            typeCharges["HIS"] = 1./(1+np.power(10, DEFAULT_PH-6.0))
            for p in PHOSPHO:
                if p in names:
                    typeCharges[p] = -1.0 - 1.0/(1.0 + np.power(10, PHOSPHO[p]["pKa"] - DEFAULT_PH))

        types = self.getTypes()
        for nm in names:
            types.addType(name = nm,
                          mass = masses[nm],
                          radius = radii[nm],
                          charge = typeCharges[nm])

        ############################################################

        # Chain termini (exact model): a bead starts a chain if it is not bonded to the previous bead,
        # and ends it if it is not bonded to the next one ('Z' beads are never termini)
        nTerm = set()
        cTerm = set()
        if not legacy:
            bondSet = set((min(int(b[0]),int(b[1])), max(int(b[0]),int(b[1]))) for b in bonds)
            if chargeTermini in ("both", "N"):
                nTerm = set(i for i in range(len(sequence)) if sequence[i] != 'Z' and (i-1, i) not in bondSet)
            if chargeTermini in ("both", "C"):
                cTerm = set(i for i in range(len(sequence)) if sequence[i] != 'Z' and (i, i+1) not in bondSet)
            self.logger.info(f"[Calvados] Charged termini ({chargeTermini}): {len(nTerm)} N-termini (+1 e, +2 Da), "
                             f"{len(cTerm)} C-termini (-1 e, +16 Da)")

        # State

        state = {}
        state["labels"] = ["id","position"]
        state["data"]   = []

        if not legacy:
            state["labels"] = ["id","position","charge","mass"]
        qPart = []                                   # per-particle charges (exact model)

        for i,s in enumerate(sequence):
            pos = np.array(coordinates[i])
            pos = pos.tolist()
            if legacy:
                state["data"].append([i,pos])
            else:
                tp = aminoacids_3to1[s]
                q = charges[tp] + (1.0 if i in nTerm else 0.0) - (1.0 if i in cTerm else 0.0)
                m = masses[tp]  + (2.0 if i in nTerm else 0.0) + (16.0 if i in cTerm else 0.0)
                state["data"].append([i,pos,float(q),float(m)])
                qPart.append(float(q))

        # Structure

        structure = {}
        structure["labels"] = ["id","type", "modelId"]
        structure["data"]   = []

        for i,s in enumerate(sequence):
            structure["data"].append([i,aminoacids_3to1[s], 0])

        # Forcefield

        forcefield = {}
        exclusions = {}
        for i in range(len(sequence)):
            exclusions[i] = []

        # Go restraints: pair scale from pLDDT and PAE (CALVADOS calc_go_scale)
        if useGo:
            N = len(sequence)
            plddt = self.__readPlddt(params["pLDDT_file"])
            pae   = self.__readPae(params["pae_file"])
            if len(plddt) != N or pae.shape != (N, N):
                self.logger.error(f"[Calvados] pLDDT ({len(plddt)} values) and PAE ({pae.shape}) must match the "
                                  f"sequence ({N} beads)")
                raise Exception("[Calvados] Wrong Go input")
            expit = lambda x: 0.5*(1.0 + np.tanh(0.5*x))                            # logistic function
            plddt = np.where(plddt > 0.0, plddt, 0.0)/100.0
            pae   = 0.5*(pae + pae.T)                                                # symmetrised
            goScale = (expit(goPlddtWidth*(np.minimum.outer(plddt, plddt) - goPlddtShift))
                       * expit(-goPaeWidth*(pae - goPaeShift)))
            goN = expit(-80.0*(goScale - 0.1))                                       # CALVADOS bondscale
            coords_arr = np.asarray(coordinates, dtype=float)
            self.logger.info(f"[Calvados] Go restraints: kGo = {kGo} kcal/mol, pLDDT shift/width = {goPlddtShift}/"
                             f"{goPlddtWidth}, PAE shift/width = {goPaeShift} A/{goPaeWidth} 1/A")

        # chain bonds
        forcefield["bonds"] = {}
        if legacy:
            forcefield["bonds"]["type"]             = ["Bond2","HarmonicCommon_K_r0"]
            forcefield["bonds"]["parameters"]       = {}
            forcefield["bonds"]["parameters"]["K"]  = Kb
            forcefield["bonds"]["parameters"]["r0"] = r0
            forcefield["bonds"]["labels"]           = ["id_i","id_j"]
        else:
            # per-bond r0: reference distance if at least one bead is in a domain (CALVADOS calc_bondlength)
            inDomain = set(ii for d in domains for ii in d)
            forcefield["bonds"]["type"]             = ["Bond2","Harmonic"]
            forcefield["bonds"]["parameters"]       = {}
            forcefield["bonds"]["labels"]           = ["id_i","id_j","K","r0"]
        forcefield["bonds"]["data"]             = []

        for ibnd in range(len(bonds)):
            bnd = bonds[ibnd]
            i = int(bnd[0])
            j = int(bnd[1])
            if legacy:
                forcefield["bonds"]["data"].append([i,j])
            elif useGo:
                # CALVADOS calc_bondlength (go): r0, reference distance, or a mixture of the two
                d_ij = float(np.linalg.norm(np.array(coordinates[i]) - np.array(coordinates[j])))
                s_ij = goScale[i, j]
                if s_ij < 0.05:
                    r0_ij = r0
                elif s_ij > 0.15:
                    r0_ij = d_ij
                else:
                    r0_ij = float(goN[i, j]*r0 + (1.0 - goN[i, j])*d_ij)
                forcefield["bonds"]["data"].append([i,j,Kb,r0_ij])
            else:
                if i in inDomain or j in inDomain:
                    r0_ij = float(np.linalg.norm(np.array(coordinates[i]) - np.array(coordinates[j])))
                else:
                    r0_ij = r0
                forcefield["bonds"]["data"].append([i,j,Kb,r0_ij])
            exclusions.setdefault(i,[]).append(j)
            exclusions.setdefault(j,[]).append(i)

        # ENM bonds
        if len(domains)>0:
            forcefield["ENM"] = {}
            forcefield["ENM"]["type"]             = ["Bond2","Harmonic"]
            forcefield["ENM"]["parameters"]       = {}
            forcefield["ENM"]["labels"]           = ["id_i", "id_j", "K", "r0"]
            forcefield["ENM"]["data"]             = []

            coords_arr = np.asarray(coordinates, dtype=float)
            for domain_loc in domains:
                # candidate pairs (i_d < j_d, same order as a double loop) from a distance matrix, then the
                # same per-pair distance and test as the original double loop
                idx = np.asarray(domain_loc, dtype=int)
                dmat = np.linalg.norm(coords_arr[idx][:,None,:] - coords_arr[idx][None,:,:], axis=2)
                iu, ju = np.triu_indices(len(idx), k=1)
                cand = dmat[iu, ju] <= thresholdDomain + 1e-6
                for a, b in zip(iu[cand], ju[cand]):
                    i = int(idx[a]); j = int(idx[b])
                    if not legacy and abs(i-j) < 2:      # CALVADOS: no restraint between i and i+1
                        continue
                    distance = float(np.linalg.norm(np.array(coordinates[i]) - np.array(coordinates[j])))
                    if distance <= thresholdDomain:
                        forcefield["ENM"]["data"].append([i, j, KENM, distance])
                        exclusions.setdefault(i,[]).append(j)
                        exclusions.setdefault(j,[]).append(i)

        # Go restraints and scaled non-bonded terms (CALVADOS add_restraints, restraint_type "go")
        if useGo:
            goPairs, scaledAtt, scaledDH = [], [], []
            scaledRep = {}                                                   # (epsilon, sigma) -> pairs
            for i in range(N-2):
                d = np.linalg.norm(coords_arr[i+2:] - coords_arr[i], axis=1)
                for j in (np.where(d <= thresholdDomain)[0] + i + 2):
                    j = int(j)
                    s_ij = goScale[i, j]
                    if s_ij < 0.05:
                        continue
                    goPairs.append([i, j, float(kGo*s_ij), float(d[j-i-2])])
                    exclusions.setdefault(i,[]).append(j)
                    exclusions.setdefault(j,[]).append(i)
                    if s_ij < 0.15:
                        n_ij = float(goN[i, j])
                        ti, tj = aminoacids_3to1[sequence[i]], aminoacids_3to1[sequence[j]]
                        lam = 0.5*(CALVADOS[version][ti]["lambda"] + CALVADOS[version][tj]["lambda"])
                        sig = 0.5*(CALVADOS[version][ti]["sigma"]  + CALVADOS[version][tj]["sigma"])
                        scaledAtt.append([i, j, n_ij*lam*epsilon, sig])
                        scaledRep.setdefault((n_ij*(1.0 - lam)*epsilon, sig), []).append([i, j])
                        qq = qPart[i]*qPart[j]
                        if qq != 0.0:
                            scaledDH.append([i, j, n_ij*qq, dielectricConstant, debyeLength, 1.0e5])

            forcefield["Go"] = {}
            forcefield["Go"]["type"]       = ["Bond2", "LennardJonesType3"]    # k [5 (d/r)^12 - 6 (d/r)^10]
            forcefield["Go"]["parameters"] = {}
            forcefield["Go"]["labels"]     = ["id_i", "id_j", "epsilon", "sigma"]
            forcefield["Go"]["data"]       = goPairs
            if scaledAtt:
                # n * Ashbaugh-Hatch = n*lambda*LJ (all r) + n*(1-lambda)*WCA (r < 2^(1/6) sigma), no cutoff
                forcefield["GoScaledAH"] = {}
                forcefield["GoScaledAH"]["type"]       = ["Bond2", "LennardJonesType1"]
                forcefield["GoScaledAH"]["parameters"] = {}
                forcefield["GoScaledAH"]["labels"]     = ["id_i", "id_j", "epsilon", "sigma"]
                forcefield["GoScaledAH"]["data"]       = scaledAtt
                for k, ((eps_k, sig_k), pairs) in enumerate(sorted(scaledRep.items())):
                    forcefield[f"GoScaledAH_WCA_{k}"] = {}
                    forcefield[f"GoScaledAH_WCA_{k}"]["type"]       = ["Bond2", "WCA"]
                    forcefield[f"GoScaledAH_WCA_{k}"]["parameters"] = {"epsilon": float(eps_k), "sigma": float(sig_k)}
                    forcefield[f"GoScaledAH_WCA_{k}"]["labels"]     = ["id_i", "id_j"]
                    forcefield[f"GoScaledAH_WCA_{k}"]["data"]       = pairs
            if scaledDH:
                # n * Yukawa, no cutoff (1e5 A)
                forcefield["GoScaledDH"] = {}
                forcefield["GoScaledDH"]["type"]       = ["Bond2", "DebyeHuckel"]
                forcefield["GoScaledDH"]["parameters"] = {}
                forcefield["GoScaledDH"]["labels"]     = ["id_i", "id_j", "chgProduct", "dielectricConstant",
                                                          "debyeLength", "cutOff"]
                forcefield["GoScaledDH"]["data"]       = scaledDH
            self.logger.info(f"[Calvados] Go: {len(goPairs)} restraints, {len(scaledAtt)} pairs with scaled AH "
                             f"({len(scaledRep)} WCA groups), {len(scaledDH)} with scaled Yukawa")
            if scaledRep:
                self.logger.warning(f"[Calvados] Go: the scaled Ashbaugh-Hatch terms use {len(scaledRep)} separate "
                                    f"Bond2/WCA entries (one per distinct epsilon, sigma), each an extra interactor: "
                                    f"exact but slower for many entries. A future UAMMD-structured version will "
                                    f"provide a dedicated potential (single entry) to make this faster.")

        # Interfaces
        if len(interfaces_A)>0:
            forcefield["Interfaces"] = {}
            forcefield["Interfaces"]["type"]             = ["Bond2","Harmonic"]
            forcefield["Interfaces"]["parameters"]       = {}
            forcefield["Interfaces"]["labels"]           = ["id_i", "id_j", "K", "r0"]
            forcefield["Interfaces"]["data"]             = []

            for i_interface in range(len(interfaces_A)):
                interface_loc_A = interfaces_A[i_interface]
                interface_loc_B = interfaces_B[i_interface]
                for i_d in range(len(interface_loc_A)):
                    for j_d in range(len(interface_loc_B)):
                        i = interface_loc_A[i_d]
                        j = interface_loc_B[j_d]
                        pos_i = np.array(coordinates[i])
                        pos_j = np.array(coordinates[j])
                        distance = float(np.linalg.norm(pos_i-pos_j))
                        if distance <= thresholdInterface:
                            forcefield["Interfaces"]["data"].append([i, j, KENM, distance])
                            exclusions.setdefault(i,[]).append(j)
                            exclusions.setdefault(j,[]).append(i)

        # Neighbour list: its cutoff is the largest interaction cutoff times cutOffVerletFactor
        sigma_max = np.max([CALVADOS[version][x]["sigma"] for x in CALVADOS[version]])
        if legacy or cutOffFactorLJ is None:
            maxCutOffLJ = cutOffLJ
        else:
            maxCutOffLJ = cutOffFactorLJ*sigma_max
        cutOffVerletFactor = max(maxCutOffLJ, cutOffDH)
        cutOffVerletFactor = (cutOffVerletFactor + skin)/cutOffVerletFactor

        #NL
        for exc in exclusions:
            exclusions[exc] = sorted(list(set(exclusions[exc])))
        forcefield["nl"] = {}
        forcefield["nl"]["type"]       = ["VerletConditionalListSet", "nonExcluded"]
        forcefield["nl"]["parameters"] = {"cutOffVerletFactor": cutOffVerletFactor}
        forcefield["nl"]["labels"]     = ["id", "id_list"]
        forcefield["nl"]["data"] = []

        for i in range(len(sequence)):
            forcefield["nl"]["data"].append([i,exclusions[i]])

        # HYDROPHOBIC (Ashbaugh-Hatch)
        forcefield["hydrophobic"] = {}
        forcefield["hydrophobic"]["type"]       = ["NonBonded", "SplitLennardJones"]
        if legacy:
            ahCut = {"cutOffFactor": cutOffLJ/sigma_max}
        elif cutOffFactorLJ is not None:
            ahCut = {"cutOffFactor": cutOffFactorLJ}
            self.logger.info(f"[Calvados] Ashbaugh-Hatch cutoff per pair: sigma_ij*{cutOffFactorLJ}")
        else:
            ahCut = {"cutOff": cutOffLJ}
            self.logger.info(f"[Calvados] Ashbaugh-Hatch cutoff for all pairs: {cutOffLJ} A")
        forcefield["hydrophobic"]["parameters"] = {**ahCut,
                                                   "epsilon_r": epsilon,
                                                   "epsilon_a": epsilon,
                                                   "condition":"nonExcluded"}
        forcefield["hydrophobic"]["labels"] = ["name_i", "name_j", "epsilon", "sigma"]
        forcefield["hydrophobic"]["data"]   = []

        for t1 in names:
            for t2 in names:
                eps = 0.5*(CALVADOS[version][t1]["lambda"] + CALVADOS[version][t2]["lambda"])
                sigma = 0.5*(CALVADOS[version][t1]["sigma"] + CALVADOS[version][t2]["sigma"])
                forcefield["hydrophobic"]["data"].append([t1,t2,eps,sigma])

        #DH
        forcefield["DH"] = {}
        forcefield["DH"]["type"]       = ["NonBonded", "DebyeHuckel"]
        if legacy:
            dhCut = {"cutOffFactor": cutOffDH/debyeLength}
        else:
            dhCut = {"cutOff": cutOffDH}
        forcefield["DH"]["parameters"] = {**dhCut,
                                          "debyeLength": debyeLength,
                                          "dielectricConstant": dielectricConstant,
                                          "condition":"nonExcluded"}

        ############################################################

        self.setState(state)
        self.setStructure(structure)
        self.setForceField(forcefield)

    def __readPlddt(self, fileName):
        """pLDDT of every residue: mean B-factor of its atoms in a PDB file (residues in file order, first
        model only), or one value per line in a text file."""
        if not os.path.exists(fileName):
            self.logger.error(f"[Calvados] pLDDT file not found (selected: {fileName})")
            raise Exception("[Calvados] File not found")
        if fileName.lower().endswith(".pdb"):
            values, keys = [], []
            with open(fileName) as f:
                for line in f:
                    if line.startswith("ENDMDL"):
                        break
                    if line.startswith("ATOM") or line.startswith("HETATM"):
                        key = (line[21], line[22:27])                    # chain, residue number + insertion code
                        if not keys or keys[-1] != key:
                            keys.append(key); values.append([])
                        values[-1].append(float(line[60:66]))
            return np.array([np.mean(v) for v in values])
        return np.atleast_1d(np.loadtxt(fileName)).astype(float)

    def __readPae(self, fileName):
        """PAE matrix (A) from an AlphaFold JSON file (EBI: [{"predicted_aligned_error": ...}],
        ColabFold: {"predicted_aligned_error": ...} or {"pae": ...})."""
        import json
        if not os.path.exists(fileName):
            self.logger.error(f"[Calvados] PAE file not found (selected: {fileName})")
            raise Exception("[Calvados] File not found")
        with open(fileName) as f:
            data = json.load(f)
        if isinstance(data, list):
            data = data[0]
        for key in ("predicted_aligned_error", "pae"):
            if key in data:
                return np.array(data[key], dtype=float)
        self.logger.error(f"[Calvados] No PAE matrix in {fileName}")
        raise Exception("[Calvados] Wrong PAE file")

    def processSelection(self,**params):

        sel = []

        if "particleId" in params:
            sel += params["particleId"]
        #if "domain" in params:
        #    selectedDomains = params["domain"]

        return sel
