"""Shared ICON benchmark evaluators and instance loaders."""
from .bot import BestOfTraps
from .loaders import make_benchmark
from .nasbench101 import NASBench101
from .nk import NK
from .qubo import QUBO
from .discrete import DiscreteBenchmark
from .labs import LABS
from .graph_coloring import GraphColoring

__all__ = ["QUBO", "NK", "BestOfTraps", "NASBench101", "DiscreteBenchmark", "LABS", "GraphColoring", "make_benchmark"]
