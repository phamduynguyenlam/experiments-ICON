"""Python 3.10/3.11 equivalent of itertools.batched."""
from itertools import islice
from botorch.optim.stopping import ExpMAStoppingCriterion as _ExpMAStoppingCriterion


class ExpMAStoppingCriterion(_ExpMAStoppingCriterion):
    def __init__(self, *args, early_stopping=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.early_stopping = early_stopping
        self.fixed_steps = 0

    def evaluate(self, fvals):
        if not self.early_stopping:
            self.fixed_steps += 1
            return self.fixed_steps >= self.maxiter
        original = getattr(super(), 'evaluate', None)
        return original(fvals=fvals) if original is not None else self(fvals)


def batched(iterable, n):
    if n < 1:
        raise ValueError('n must be at least one')
    iterator = iter(iterable)
    while batch := tuple(islice(iterator,n)):
        yield batch
