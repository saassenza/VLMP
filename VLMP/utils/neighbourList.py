import math
import logging

# UAMMD-structured VerletConditionalListSet: default cutOffVerletFactor (VerletConditionalListSet.cuh)
DEFAULT_VERLET_FACTOR = 1.1
# With fewer cells than this in a dimension, versions of UAMMD-structured before a8ebd3f (28/12/2026) count pairs twice
MIN_CELLS_OLD_UAMMD = 3


def _table_max(entry, column):
    labels = entry.get("labels", [])
    if column not in labels or not entry.get("data"):
        return None
    i = labels.index(column)
    return max(float(row[i]) for row in entry["data"])


def _interaction_cutoff(entry):
    """Largest cutoff (simulation length units) of a NonBonded entry, or None if it cannot be read.
    Explicit cutoffs: every parameter whose name starts with "cutOff" (cutOff, cutOffNP, cutOffDH, ...),
    except the factors. cutOffFactor: factor x largest sigma of the entry's table (Lennard-Jones-like
    potentials) or, without a sigma column, factor x Debye length (DebyeHuckel, softDH). cutOffNPFactor and
    cutOffDHFactor (KimHummer, DLVO): factor x largest sigma and factor x Debye length. If the length is not
    known here, the cutoff is skipped."""
    p = entry.get("parameters", {}) or {}
    cuts = [float(v) for k, v in p.items()
            if k.startswith("cutOff") and "Factor" not in k and isinstance(v, (int, float))]
    smax = _table_max(entry, "sigma")
    debye = p.get("debyeLength")
    for factor, length in (("cutOffFactor", smax if smax is not None else debye),
                           ("cutOffNPFactor", smax), ("cutOffDHFactor", debye)):
        if factor in p and length is not None:
            cuts.append(float(p[factor]) * float(length))
    return max(cuts) if cuts else None


def checkCellListBox(sim, simulationName=""):
    """Check the size of the box against the largest cutoff of the (top-level) force field, if there is a
    VerletConditionalListSet:
      - box smaller than twice the cutoff in a dimension: ValueError. UAMMD-structured computes only the interaction
        with the closest periodic image, and others would be inside the cutoff;
      - fewer than 3 cells of size cutOffVerletFactor x cutoff in a dimension: warning. It is right with
        UAMMD-structured a8ebd3f (28/12/2026) or later, but earlier versions count some pairs up to 8 times without
        any message (found with the CALVADOS Rg test, 2026-11-21: Hst5 in a 127.4 A box with a 40 A cutoff,
        Rg 2.5% too small).
    Returns the smallest number of cells (None if nothing was checked)."""
    logger = logging.getLogger("VLMP")
    try:
        ens = sim["global"]["ensemble"]
        box = ens["data"][0][ens["labels"].index("box")]
        ff = sim["topology"]["forceField"]
    except (KeyError, ValueError, IndexError, TypeError):
        return None

    rcs, factors = [], []
    for name in ff:
        entry = ff[name]
        etype = entry.get("type", [None])
        if etype[0] == "VerletConditionalListSet":
            p = entry.get("parameters", {}) or {}
            factors.append(float(p.get("cutOffVerletFactor", DEFAULT_VERLET_FACTOR)))
            if isinstance(p.get("cutOff"), (int, float)):
                rcs.append(float(p["cutOff"]))
        elif etype[0] == "NonBonded":
            rc = _interaction_cutoff(entry)
            if rc is None:
                logger.debug(f"[checkCellListBox] {simulationName}: cutoff of \"{name}\" unknown, not checked")
            else:
                rcs.append(rc)
    if not factors or not rcs:
        return None

    rc = max(rcs)
    cell = max(factors) * rc
    lengths = [float(L) for L in box if math.isfinite(float(L)) and float(L) > 0.0]
    if not lengths:
        return None
    if min(lengths) < 2.0 * rc:
        msg = (f"[checkCellListBox] {simulationName}: box {list(box)} smaller than twice the largest cutoff "
               f"({rc:g}): use a box >= {2.0 * rc:g} in every dimension.")
        logger.error(msg)
        raise ValueError(msg)
    cells = math.floor(min(lengths) / cell)
    if cells < MIN_CELLS_OLD_UAMMD:
        logger.warning(f"[checkCellListBox] {simulationName}: box {list(box)} with fewer than {MIN_CELLS_OLD_UAMMD} "
                       f"cells of {cell:g} (cutOffVerletFactor {max(factors):g} x cutoff {rc:g}) in a dimension. "
                       f"It needs UAMMD-structured a8ebd3f (28/12/2026) or later: earlier versions silently count "
                       f"pairs several times. With a box >= {MIN_CELLS_OLD_UAMMD * cell:g} any version is right.")
    return cells
