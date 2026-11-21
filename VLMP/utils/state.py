import logging

# Per-particle properties that may appear in a state and otherwise default to the value of the type
TYPE_PROPERTIES = ("charge", "mass", "radius")


def _complete(sim, label, types):
    state  = sim["state"]
    struct = sim["topology"]["structure"]
    idIndexSt   = state["labels"].index("id")
    idIndexSr   = struct["labels"].index("id")
    typeIndexSr = struct["labels"].index("type")
    typeOf = {row[idIndexSr]: row[typeIndexSr] for row in struct["data"]}
    state["labels"].append(label)
    for row in state["data"]:
        row.append(types[typeOf[row[idIndexSt]]][label])


def harmonizeTypeProperties(sim1, sim2, types):
    """Make the per-particle columns charge/mass/radius of two simulations agree before merging them
    (pyUAMMD can only merge states with the same labels). A column present in only one of the two is
    added to the other one, filled with the values of the types (types: dict name -> {"charge",
    "mass", "radius", ...}, e.g. types.getTypes() of a VLMP types component). Simulations without
    state or structure are left unchanged."""
    for s in (sim1, sim2):
        if "state" not in s or "topology" not in s or "structure" not in s["topology"]:
            return
    for label in TYPE_PROPERTIES:
        in1 = label in sim1["state"]["labels"]
        in2 = label in sim2["state"]["labels"]
        if in1 and not in2:
            _complete(sim2, label, types)
        elif in2 and not in1:
            _complete(sim1, label, types)
        if in1 != in2:
            logging.getLogger("VLMP").debug(f"[harmonizeTypeProperties] per-particle \"{label}\" completed from types")
