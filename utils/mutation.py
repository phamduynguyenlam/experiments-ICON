"""Mutation redraw probability capped by the expected number of changed coordinates."""
import math


def default_mutation_epsilon(action_sizes):
    sizes = tuple(action_sizes)
    if not sizes or any(type(d) is not int or d < 2 for d in sizes):
        raise ValueError('Mutation requires nonempty action cardinalities >= 2')
    return min(.075, 4.8 / math.fsum(1-1/d for d in sizes))
