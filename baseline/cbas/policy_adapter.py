import math
import torch
from torch import nn
from utils.continuous_policy import ContinuousARPolicy


class ARSearchDistribution(nn.Module):
    def __init__(self, action_sizes, hidden=20, layers=1, *, uniform=False):
        super().__init__()
        self.policy = ContinuousARPolicy(len(action_sizes), hidden, layers,
                                         uniform_mix=0., action_sizes=action_sizes)
        if uniform:
            with torch.no_grad():
                self.policy.backbone.net[-1].weight.zero_()
                self.policy.backbone.net[-1].bias.zero_()

    def sample(self, sample_shape=torch.Size([1])):
        shape = torch.Size(sample_shape)
        device = next(self.parameters()).device
        with torch.no_grad():
            X = self.policy.sample(torch.empty(shape.numel(), 0, device=device))
        return X.reshape(*shape, self.policy.dimension).long()

    def log_prob(self, X):
        shape = X.shape[:-1]
        flat = X.reshape(-1, self.policy.dimension).long()
        context = torch.empty(len(flat), 0, device=X.device)
        return self.policy.log_prob(flat, context).reshape(shape)


class UniformPrior(nn.Module):
    def __init__(self, action_sizes):
        super().__init__()
        self.register_buffer('log_density', torch.tensor(
            -sum(math.log(int(size)) for size in action_sizes), dtype=torch.float64))

    def log_prob(self, X):
        return self.log_density.to(X.device).expand(X.shape[:-1])
