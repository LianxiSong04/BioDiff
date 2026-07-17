"""Biophysical source simulation: the NMM engine that bootstraps the prior."""

from biodiff.simulate.connectome import Connectome, build_connectome, discretize_delays, grow_patch
from biodiff.simulate.dataset import build_network, simulate_dataset
from biodiff.simulate.jansen_rit import JansenRitNetwork, JRParams

__all__ = [
    "Connectome",
    "build_connectome",
    "discretize_delays",
    "grow_patch",
    "build_network",
    "simulate_dataset",
    "JansenRitNetwork",
    "JRParams",
]
