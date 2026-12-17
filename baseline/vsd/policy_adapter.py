import torch
from . import load_upstream

load_upstream()
from vsd.proposals import SearchDistribution
from utils.continuous_policy import ContinuousARPolicy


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
