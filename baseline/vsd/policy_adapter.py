import math
import torch
from . import load_upstream

load_upstream()
from vsd.proposals import SearchDistribution, MultiCategoricalProposal
from utils.continuous_policy import ContinuousARPolicy


class UniformPrior(torch.nn.Module):
    """Uniform joint density over the benchmark's valid categorical encoding."""
    def __init__(self, action_sizes):
        super().__init__()
        self.register_buffer('log_density', torch.tensor(
            -sum(math.log(int(card)) for card in action_sizes), dtype=torch.float64))

    def log_prob(self, X):
        return self.log_density.to(X.device).expand(X.shape[:-1])


class MeanFieldSearchDistribution(MultiCategoricalProposal):
    """Upstream independent categorical policy with mixed-cardinality masking."""
    def __init__(self, action_sizes):
        super().__init__(len(action_sizes), max(action_sizes))
        allowed = torch.arange(self.k)[None, :] < torch.tensor(action_sizes)[:, None]
        self.register_buffer('allowed', allowed)

    def _construct_q(self):
        logits = self.phi.masked_fill(~self.allowed, -torch.inf)
        return torch.distributions.Independent(torch.distributions.Categorical(logits=logits), 1)


class ICONSearchDistribution(SearchDistribution):
    def __init__(self, dimension, hidden=20, layers=1, action_sizes=None):
        super().__init__()
        self.policy = ContinuousARPolicy(dimension,hidden,layers,action_sizes=action_sizes)

    def sample(self, sample_shape=torch.Size([1])):
        shape = torch.Size(sample_shape)
        device = next(self.parameters()).device
        with torch.no_grad():
            samples = self.policy.sample(torch.empty(shape.numel(),0,device=device))
        return samples.reshape(*shape,self.policy.dimension).long()

    def log_prob(self, X):
        shape = X.shape[:-1]
        flat = X.reshape(-1,self.policy.dimension).long()
        return self.policy.log_prob(flat,torch.empty(len(flat),0,device=flat.device)).reshape(shape)

    def forward(self, samples=None):
        """Fresh AR samples followed by differentiable, trusted teacher forcing."""
        count = self.samples if samples is None else samples
        X = self.sample(torch.Size([count]))
        return X,self.policy.log_prob_trusted(X,torch.empty(count,0,device=X.device))
