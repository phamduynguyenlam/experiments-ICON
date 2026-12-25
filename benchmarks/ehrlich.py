"""Adapter for poli-core's EhrlichBlackBox (not EhrlichHoloBlackBox)."""
import hashlib
import random
from importlib.metadata import version

import numpy as np
import torch

from .qubo import validate_solutions


class Ehrlich:
    alphabet_size = 20
    maximize = True
    optimal_fitness = 1.

    def __init__(self, n, instance, motif_length=4, n_motifs=2):
        if n < motif_length*n_motifs or min(motif_length,n_motifs)<1:
            raise ValueError('Ehrlich requires n >= motif_length * n_motifs > 0')
        try:
            from poli.objective_repository.ehrlich.register import EhrlichBlackBox
        except ImportError as error:
            raise ImportError('Install Ehrlich support: python -m pip install "poli-core==1.3.1"') from error
        # Poli seeds global RNGs during construction; preserve optimizer initialization.
        numpy_state,python_state = np.random.get_state(),random.getstate()
        try:
            with torch.random.fork_rng():
                self.oracle = EhrlichBlackBox(sequence_length=n,motif_length=motif_length,
                    n_motifs=n_motifs,quantization=motif_length,seed=int(instance),
                    return_value_on_unfeasible=-np.inf)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        self.dimension = n
        self.alphabet = np.asarray(self.oracle.alphabet)
        self.instance_id = f'ehrlich-n{n}-m{n_motifs}-l{motif_length}-q{motif_length}-i{instance}'
        fingerprint = hashlib.sha256()
        for field in ('transition_matrix','motifs','offsets'):
            fingerprint.update(repr(getattr(self.oracle,field)).encode())
        self.instance_metadata = dict(source='poli.EhrlichBlackBox',poli_version=version('poli-core'),
            instance_seed=int(instance),alphabet=self.alphabet.tolist(),motif_length=motif_length,
            n_motifs=n_motifs,quantization=motif_length,optimal_fitness=1.,
            infeasible_fitness='-inf',normalization='none',sha256=fingerprint.hexdigest())

    @torch.no_grad()
    def evaluate(self, X):
        validate_solutions(X,self.dimension,self.alphabet_size)
        if not len(X):
            return torch.empty(0,dtype=torch.double,device=X.device)
        sequences = self.alphabet[X.detach().cpu().long().numpy()]
        values = np.asarray(self.oracle(sequences),dtype=float).reshape(-1)
        if np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError('Ehrlich returned NaN or +inf')
        return torch.as_tensor(values,dtype=torch.double,device=X.device)
