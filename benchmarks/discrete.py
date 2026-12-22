"""Binary LeadingOnes and Nevergrad's n//4 Jump, in maximizing convention."""
import torch

from .qubo import validate_solutions


class DiscreteBenchmark:
    alphabet_size = 2
    maximize = True

    def __init__(self, name, n):
        if name not in ('leadingones', 'jump') or type(n) is not int or n < 1:
            raise ValueError('Expected leadingones or jump with positive integer dimension')
        self.name, self.dimension = name, n
        self.optimal_fitness = n
        self.jump_size = n // 4
        self.instance_id = f'{name}-n{n}-alternating'
        self.instance_metadata = {
            'source': 'analytic', 'variant': 'nevergrad-discretefunction-binary',
            'source_url': 'https://github.com/facebookresearch/nevergrad/blob/main/nevergrad/functions/corefuncs.py',
            'target': 't[i] = i % 2 (zero-based)', 'optimal_fitness': n,
            'fitness_transform': 'n - loss' if name == 'leadingones' else 'n - floor(n/4) - loss',
        }
        if name == 'jump':
            self.instance_metadata['jump_size'] = self.jump_size

    @torch.no_grad()
    def evaluate(self, X):
        validate_solutions(X, self.dimension, 2)
        correct = X == torch.arange(self.dimension, device=X.device).remainder(2)
        if self.name == 'leadingones':
            return correct.long().cumprod(dim=1).sum(dim=1).float()
        matches = correct.sum(dim=1)
        return torch.where((matches == self.dimension) | (matches <= self.dimension-self.jump_size),
                           matches, self.dimension-self.jump_size-matches).float()
