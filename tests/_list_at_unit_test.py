"""MeliteListAt — the list element door (F62) unit arms.

Run: python3 tests/_list_at_unit_test.py (inside the pack).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "nodes.py"
SPEC = importlib.util.spec_from_file_location("melite_utility_nodes_list_at", MODULE_PATH)
assert SPEC and SPEC.loader
nodes = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = nodes
SPEC.loader.exec_module(nodes)

failures: list[str] = []


def arm(name: str, ok: bool) -> None:
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)


# 1 — registration: both mappings name the door
arm(
    "registered in both mappings",
    nodes.NODE_CLASS_MAPPINGS.get("MeliteListAt") is nodes.MeliteListAt
    and "MeliteListAt" in nodes.NODE_DISPLAY_NAME_MAPPINGS,
)

# 2 — the list-input seat: INPUT_IS_LIST consumes the whole list
arm(
    "INPUT_IS_LIST declares the whole-list seat",
    nodes.MeliteListAt.INPUT_IS_LIST is True,
)

# 3 — the element law: index picks in the list's own order
a, b, c = {"samples": "a"}, {"samples": "b"}, {"samples": "c"}
node = nodes.MeliteListAt()
arm("index 0 takes the first", node.at([a, b, c], 0) == (a,))
arm("index 2 takes the last", node.at([a, b, c], 2) == (c,))

# 4 — a repeat-last index list (INPUT_IS_LIST scalar widget spelling)
arm("a list-spelled index takes its last", node.at([a, b], [0, 1]) == (b,))

# 5 — refusals: loud, by name
for name, items, index in (
    ("scalar input refuses", "not-a-list", 0),
    ("empty list refuses", [], 0),
    ("negative index refuses", [a], -1),
    ("index past the end refuses", [a, b], 2),
):
    try:
        node.at(items, index)
    except ValueError as exc:
        arm(name + f" ({str(exc)[:28]}…)", True)
    else:
        arm(name, False)

# 6 — the collector face: pin order IS member order, gaps refuse loud
node_c = nodes.MeliteCollectLatents()
arm(
    "collects in pin order",
    node_c.collect(latent_0=a, latent_1=c) == ([a, c],),
)
arm(
    "OUTPUT_IS_LIST declares the list-typed output",
    nodes.MeliteCollectLatents.OUTPUT_IS_LIST == (True,)
    and nodes.MeliteCollectLatents.RETURN_TYPES == ("LATENT",),
)
arm(
    "registered in both mappings",
    nodes.NODE_CLASS_MAPPINGS.get("MeliteCollectLatents") is nodes.MeliteCollectLatents
    and "MeliteCollectLatents" in nodes.NODE_DISPLAY_NAME_MAPPINGS,
)
try:
    node_c.collect(latent_0=a, latent_2=c, latent_4=a)
except ValueError as exc:
    arm("gaps refuse loud (" + str(exc)[:24] + "…)", "latent_1" in str(exc) and "latent_3" in str(exc))
else:
    arm("gaps refuse loud", False)
try:
    node_c.collect()
except ValueError as exc:
    arm("no members refuses loud", "no latents" in str(exc))
else:
    arm("no members refuses loud", False)

# 7 — the round trip: collect then list-at yields the member back
joined = node_c.collect(latent_0=a, latent_1=c)[0]
arm("collect -> ListAt round trip", node.at(joined, 0) == (a,) and node.at(joined, 1) == (c,))

print(f"\n{len(failures)} red arms" if failures else "\nall green")
sys.exit(1 if failures else 0)
