"""Shuffled MaleCNS wiring for plug-in connectome simulations.

    from wiring import load_connectome, shuffle_wiring
    con = load_connectome("data/raw")
    w = shuffle_wiring(con, "degree", seed=0, draw=7)
    w.W          # scipy CSR, W[pre, post] = signed synapse count
"""
from wiring import shuffles as _shuffles  # noqa: F401  (registers native, full, sign, within_neuron)
from wiring import rewire as _rewire      # noqa: F401  (registers degree, region)  -- ladder order
from wiring.api import ShuffleCheckError, Wiring, list_kinds, shuffle_wiring
from wiring.connectome import Connectome, load_connectome
from wiring.registry import KINDS, DrawContext, register

__all__ = ["Connectome", "DrawContext", "KINDS", "ShuffleCheckError", "Wiring", "list_kinds",
           "load_connectome", "register", "shuffle_wiring"]
