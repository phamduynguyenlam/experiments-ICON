"""Fixed-order autoregressive policy with one MLP per variable."""
import math
import torch
from torch import nn

from .categorical import mix_categorical_logits
from .masked_network import MaskedConditionalNetwork

# CPU/CUDA equivalence and all benchmark configurations passed; see docs/ar_sampler.md.
FAST_SAMPLING_ENABLED = True


class ContinuousARPolicy(nn.Module):
    input_encoding = 'masked-onehot+visibility+target-embedding'
    combiner_type = 'per-variable-prefix-mlp'

    def __init__(self, dimension, hidden=64, layers=2, embedding_dim=16,
                 *, uniform_mix=0., action_sizes=None):
        super().__init__()
        self.dimension = dimension
        self.conditioning_dim = 0
        self.action_sizes = tuple(action_sizes) if action_sizes is not None else None
        if self.action_sizes is not None and (len(self.action_sizes)!=dimension or min(self.action_sizes)<2):
            raise ValueError('Expected one action cardinality >= 2 per variable')
        if not 0<=uniform_mix<1:
            raise ValueError('Continuous uniform mixture must be in [0,1)')
        self.alphabet_size = max(self.action_sizes) if self.action_sizes is not None else 2
        self.uniform_mix = uniform_mix
        self.backbone = MaskedConditionalNetwork(dimension,self.alphabet_size,hidden,layers,embedding_dim)
        if self.action_sizes is not None:
            mask = torch.arange(self.alphabet_size) < torch.tensor(self.action_sizes)[:,None]
            self.register_buffer('valid_actions',mask,persistent=False)
    def _logits(self, X, visibility, variables, variable_index=None):
        raw = self.backbone(X,visibility,variables,variable_index=variable_index)
        return self._action_logits(raw,variables)

    def _action_logits(self, raw, variables):
        if self.action_sizes is None:
            bit_logit = raw[...,1]-raw[...,0]
            return mix_categorical_logits(torch.stack((torch.zeros_like(bit_logit),bit_logit),-1),self.uniform_mix)
        valid = self.valid_actions[variables]
        logs = raw.masked_fill(~valid,-torch.inf).log_softmax(-1)
        if self.uniform_mix:
            uniform_mass = math.log(self.uniform_mix)-valid.sum(-1,keepdim=True).to(raw.dtype).log()
            # Avoid logaddexp(-inf, -inf), whose gradient is undefined.
            logs = torch.logaddexp(logs.masked_fill(~valid,0.)+math.log1p(-self.uniform_mix),uniform_mass)
        return logs.masked_fill(~valid,-torch.inf)

    def action_logits(self, X, U):
        """Score target variables in their original columns under each row's order."""
        if X.shape != (len(U),self.dimension) or U.shape != (len(X),self.conditioning_dim):
            raise ValueError('Incompatible continuous solution/latent shapes')
        if self.action_sizes is not None:
            if X.dtype!=torch.long or ((X<0)|(X>=self.valid_actions.sum(-1))).any():
                raise ValueError('Solution includes an invalid categorical action')
        elif not ((X==0)|(X==1)).all():
            raise ValueError('continuous-ar requires binary solutions')
        natural = self.backbone.variable_indices
        variables = natural.expand(len(X),-1)
        prefix = self.backbone.prefix_visibility.expand(len(X),-1,-1)
        return self._logits(X,prefix,variables)

    @torch.no_grad()
    def sample(self, U, return_action_log_probs=False, *, generator=None):
        sampler = self.sample_fast if FAST_SAMPLING_ENABLED else self.sample_reference
        return sampler(U,return_action_log_probs,generator=generator)

    @torch.no_grad()
    def sample_fast(self, U, return_action_log_probs=False, *, generator=None):
        if U.ndim != 2 or U.shape[1] != self.conditioning_dim:
            raise ValueError('Expected empty context tensor [B,0]')
        X = torch.empty(len(U),self.dimension,dtype=torch.long,device=U.device)
        features = torch.zeros(len(U),self.dimension*self.alphabet_size,
                               dtype=self.backbone.variable_embedding.weight.dtype,device=U.device)
        bias = self.backbone.sampling_bias()
        logs = torch.empty(len(U),self.dimension,dtype=features.dtype,device=U.device) if return_action_log_probs else None
        for j in range(self.dimension):
            raw = self.backbone.sampling_logits(features,j,bias)
            if self.alphabet_size==2:
                probability = (raw[:,1]-raw[:,0]).sigmoid()
                if self.uniform_mix:
                    probability = probability*(1-self.uniform_mix)+self.uniform_mix/2
                bits = torch.bernoulli(probability,generator=generator).long()
                if return_action_log_probs:
                    logits = self._action_logits(raw,j)
            else:
                logits = self._action_logits(raw,j)
                # Mixed-domain action logits are already normalized log probabilities.
                bits = torch.multinomial(logits.exp(),1,generator=generator).squeeze(-1)
            X[:,j] = bits
            if return_action_log_probs:
                normalized = logits.log_softmax(-1) if self.alphabet_size==2 else logits
                logs[:,j] = normalized.gather(1,bits[:,None]).squeeze(1)
            if j+1<self.dimension:
                features[:,j*self.alphabet_size:(j+1)*self.alphabet_size].scatter_(1,bits[:,None],1.)
        return (X,logs) if return_action_log_probs else X

    @torch.no_grad()
    def sample_reference(self, U, return_action_log_probs=False, *, generator=None):
        if U.ndim != 2 or U.shape[1] != self.conditioning_dim:
            raise ValueError('Expected empty context tensor [B,0]')
        X = torch.zeros(len(U),self.dimension,dtype=torch.long,device=U.device)
        logs = []
        prefix = torch.zeros_like(X,dtype=torch.bool)
        rows = torch.arange(len(U),device=U.device)
        for j in range(self.dimension):
            variables = torch.full((len(U),),j,device=U.device,dtype=torch.long)
            logits = self._logits(X,prefix,variables,variable_index=j)
            bits = (torch.distributions.Categorical(logits=logits).sample() if generator is None
                    else torch.multinomial(logits.softmax(-1),1,generator=generator).squeeze(-1))
            X[rows,variables] = bits
            if return_action_log_probs:
                logs.append(logits.log_softmax(-1).gather(1,bits[:,None]).squeeze(1))
            prefix[rows,variables] = True
        if not return_action_log_probs:
            return X
        logs = torch.stack(logs,1)
        return X,logs

    def log_prob(self, X, Z):
        """Paired joint log-likelihoods, indexed by solution row."""
        logs = self.action_logits(X,Z).log_softmax(-1)
        return logs.gather(-1,X.long().unsqueeze(-1)).squeeze(-1).sum(-1,dtype=torch.float64)

    def parameter_counts(self):
        return {'backbone':sum(p.numel() for p in self.backbone.parameters()),
                'total':sum(p.numel() for p in self.parameters())}
