import torch
from torch import nn
from torch.nn import functional as F


def ensemble_moments(means, variances):
    """Moment match Gaussian members, with centered arithmetic for stability."""
    mean = means.mean(0)
    variance = (variances + (means-mean).square()).mean(0)
    return mean, variance.clamp_min(1e-6)


class GaussianEnsemble(nn.Module):
    def __init__(self, action_sizes, hidden=64, members=5, lr=.001):
        super().__init__()
        self.action_sizes = tuple(action_sizes)
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(sum(action_sizes), hidden), nn.ReLU(), nn.Linear(hidden, 2))
            for _ in range(members)])
        self.lr = lr
        self.optimizers = None
        self.register_buffer('center', torch.tensor(0.))
        self.register_buffer('scale', torch.tensor(1.))

    @torch.no_grad()
    def set_normalization(self, warmup_fitness):
        if not torch.isfinite(warmup_fitness).all():
            raise ValueError('CbAS requires finite warmup fitness')
        self.center.copy_(warmup_fitness.mean())
        self.scale.copy_(warmup_fitness.std(unbiased=False).clamp_min(1e-8))

    def encode(self, X):
        return torch.cat([F.one_hot(X[:, j].long(), size)
                          for j, size in enumerate(self.action_sizes)], dim=-1).to(self.center.dtype)

    @staticmethod
    def parameters_to_moments(prediction):
        return prediction[..., 0], F.softplus(prediction[..., 1])+1e-6

    def predict(self, X):
        features = self.encode(X)
        moments = [self.parameters_to_moments(member(features)) for member in self.members]
        return ensemble_moments(torch.stack([m for m, _ in moments]),
                                torch.stack([v for _, v in moments]))

    def fit(self, X, fitness, steps=50, batch_size=32):
        if not torch.isfinite(fitness).all():
            raise ValueError('CbAS surrogate requires finite evaluated fitness')
        if self.optimizers is None:
            self.optimizers = [torch.optim.Adam(member.parameters(), lr=self.lr) for member in self.members]
        features = self.encode(X).detach()
        targets = ((fitness-self.center)/self.scale).detach()
        losses = []
        for member, optimizer in zip(self.members, self.optimizers):
            for _ in range(steps):
                indices = torch.randint(len(X), (batch_size,), device=X.device)
                mean, variance = self.parameters_to_moments(member(features[indices]))
                loss = .5*(variance.log()+(targets[indices]-mean).square()/variance).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite CbAS oracle Gaussian NLL')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach()))
        return sum(losses)/len(losses)
