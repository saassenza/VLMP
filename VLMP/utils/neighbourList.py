import math
import logging

# UAMMD-structured VerletConditionalListSet: default cutOffVerletFactor (VerletConditionalListSet.cuh)
DEFAULT_VERLET_FACTOR = 1.1
# The UAMMD cell list needs at least this many cells per periodic dimension
MIN_CELLS = 3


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
    potentials); without a sigma column the cutoff is not known here and the entry is skipped."""
    p = entry.get("parameters", {}) or {}
    cuts = [float(v) for k, v in p.items()
            if k.startswith("cutOff") and "Factor" not in k and isinstance(v, (int, float))]
    if "cutOffFactor" in p:
        smax = _table_max(entry, "sigma")
        if smax is not None:
            cuts.append(float(p["cutOffFactor"]) * smax)
    return max(cuts) if cuts else None


def checkCellListBox(sim, simulationName="", minCells=MIN_CELLS):
    """Check that the box is large enough for the UAMMD cell list behind every VerletConditionalListSet
    of the (top-level) force field: floor(L / (cutOffVerletFactor x largest cutoff)) >= 3 in each
    dimension. With fewer cells UAMMD does not stop: with 2 cells the neighbour cells -1 and +1 are the
    same cell, it is traversed twice and the pairs in it interact twice (UAMMD core CellListBase has the
    "less than 3 cells" check commented out). Found with the CALVADOS Rg test (2026-11-21): Hst5 in a
    127.4 A box with a 40 A cutoff, Rg 2.5% too small.
    Raises ValueError if the box is too small; returns the smallest number of cells (None if nothing
    was checked)."""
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

    cell = max(factors) * max(rcs)
    cells = [math.floor(float(L) / cell) for L in box if math.isfinite(float(L)) and float(L) > 0.0]
    if not cells:
        return None
    if min(cells) < minCells:
        msg = (f"[checkCellListBox] {simulationName}: box {list(box)} too small for the UAMMD cell list: "
               f"{min(cells)} cell(s) of {cell:g} (cutOffVerletFactor {max(factors):g} x cutoff {max(rcs):g}) "
               f"per dimension, at least {minCells} needed; use a box >= {minCells * cell:g} in every "
               f"dimension. With fewer cells UAMMD-structured silently counts pairs twice.")
        logger.error(msg)
        raise ValueError(msg)
    return min(cells)
