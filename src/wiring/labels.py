"""Neuron labels the shuffles use: sign (excitatory / inhibitory) and flow (sensory / central / motor)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Shiu et al. 2024 LIF convention: GABA and glutamate inhibit, every other label excites, including
# histamine (mostly optic-lobe photoreceptors), modulators and "unclear". Pass another set to
# load_connectome(inhibitory=...) for a sensitivity branch, e.g. {"gaba", "glutamate", "histamine"}.
INHIBITORY_NT = frozenset({"gaba", "glutamate"})
_NT_ALIASES = {"glu": "glutamate", "ach": "acetylcholine", "da": "dopamine", "oa": "octopamine",
               "5ht": "serotonin", "5-ht": "serotonin", "his": "histamine", "ha": "histamine"}

# The meeting's "external -> internal -> external" layers, derived from the MaleCNS `superclass` label.
FLOWS = ("sensory", "central", "motor", "other")
_MOTOR_WORDS = ("motor", "efferent", "endocrine")
_OTHER_LABELS = ("", "None", "nan", "ENS")


def normalize_nt(nt) -> pd.Series:
    """Lower-case transmitter names, with common abbreviations expanded (Glu -> glutamate)."""
    s = pd.Series(nt, dtype=object).fillna("unknown").astype(str).str.strip().str.lower()
    return s.replace(_NT_ALIASES)


def sign_from_nt(nt, inhibitory=INHIBITORY_NT) -> np.ndarray:
    """+1 (excitatory) or -1 (inhibitory) per neuron, from its consensus neurotransmitter."""
    inhibitory = set(normalize_nt(list(inhibitory)))
    return np.where(normalize_nt(nt).isin(inhibitory), -1, 1).astype(np.int8)


def flow_from_superclass(superclass) -> np.ndarray:
    """Flow code per neuron, an index into FLOWS.

    sensory: superclass contains "sensory" (vnc_sensory, cb_sensory, ol_sensory, sensory_ascending, ...)
    motor:   contains "motor", "efferent" or "endocrine" (vnc_motor, cb_motor, vnc_efferent, ...)
    other:   no superclass, or ENS
    central: everything else (intrinsic, visual projection, ascending, descending, ...)
    """
    sc = pd.Series(superclass, dtype=object).fillna("").astype(str)
    code = np.full(len(sc), FLOWS.index("central"), np.int8)
    code[sc.str.contains("|".join(_MOTOR_WORDS)).to_numpy()] = FLOWS.index("motor")
    code[sc.str.contains("sensory").to_numpy()] = FLOWS.index("sensory")
    code[sc.isin(_OTHER_LABELS).to_numpy()] = FLOWS.index("other")
    return code
