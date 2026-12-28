"""Target-conditioned MLPs with explicit visibility masks."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class PerVariableLinear(nn.Module):
    def __init__(self, dimension, in_features, out_features):
        super().__init__()
        bound = 1/math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(dimension,out_features,in_features).uniform_(-bound,bound))
        self.bias = nn.Parameter(torch.empty(dimension,out_features).uniform_(-bound,bound))

    def forward(self, values, variable_index=None):
        if values.ndim==3:
            projected = torch.bmm(values.transpose(0,1),self.weight.transpose(1,2))
            return projected.transpose(0,1)+self.bias
        if isinstance(variable_index,torch.Tensor):
            weight = self.weight[variable_index]
            return torch.bmm(weight,values.unsqueeze(-1)).squeeze(-1)+self.bias[variable_index]
        return F.linear(values,self.weight[variable_index],self.bias[variable_index])


class MaskedConditionalNetwork(nn.Module):
    def __init__(self, dimension, alphabet_size, hidden, layers, embedding_dim):
        super().__init__()
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.variable_embedding = nn.Embedding(dimension, embedding_dim)
        width = dimension * (alphabet_size + 1) + embedding_dim
        blocks = []
        for _ in range(layers):
            blocks += [PerVariableLinear(dimension,width,hidden),nn.Tanh()]
            width = hidden
        self.net = nn.Sequential(*blocks,PerVariableLinear(dimension,width,alphabet_size))
        indices = torch.arange(dimension)
        self.register_buffer('variable_indices', indices, persistent=False)
        self.register_buffer('prefix_visibility', indices[None,:]<indices[:,None], persistent=False)

    def sampling_bias(self):
        """Compute the prefix-independent first-layer contribution once per draw."""
        first = self.net[0]
        offset = self.dimension*self.alphabet_size
        visibility = self.prefix_visibility.to(first.weight.dtype)
        return (first.bias
                + (first.weight[:,:,offset:offset+self.dimension]*visibility[:,None]).sum(-1)
                + (first.weight[:,:,offset+self.dimension:]
                   *self.variable_embedding.weight[:,None]).sum(-1))

    def sampling_logits(self, prefix_features, variable_index, bias):
        """Same MLP, using cached one-hot prefix and static first-layer bias."""
        first = self.net[0]
        end = variable_index*self.alphabet_size
        hidden = F.linear(prefix_features[:,:end], first.weight[variable_index,:,:end],
                          bias[variable_index])
        for layer in self.net[1:]:
            hidden = (layer(hidden,variable_index) if isinstance(layer,PerVariableLinear)
                      else layer(hidden))
        return hidden

    def forward_all(self, X):
        """Natural-order teacher forcing, without a [B,n,n,K] feature tensor."""
        first = self.net[0]
        width = self.dimension*self.alphabet_size
        values = F.one_hot(X.long(), self.alphabet_size).to(first.weight.dtype).flatten(1)
        mask = self.prefix_visibility.repeat_interleave(self.alphabet_size,dim=1)
        weight = (first.weight[:,:,:width]*mask[:,None]).reshape(-1,width)
        hidden = F.linear(values,weight,self.sampling_bias().flatten()).reshape(
            len(X),self.dimension,-1)
        for layer in self.net[1:]:
            hidden = layer(hidden)
        return hidden

    def forward(self, X, visibility=None, variable=None, *, variable_index=None):
        if visibility is None and variable is None:
            return self.forward_all(X)
        return self.forward_reference(X,visibility,variable,variable_index=variable_index)

    def forward_reference(self, X, visibility, variable, *, variable_index=None):
        values = F.one_hot(X.long(), self.alphabet_size).to(self.variable_embedding.weight.dtype)
        if visibility.ndim == 3:
            values = values[:, None]
        masked_values = values * visibility.unsqueeze(-1)
        features = torch.cat([masked_values.flatten(-2), visibility.to(values.dtype), self.variable_embedding(variable)], -1)
        hidden = features
        for index in range(len(self.net)-1):
            layer = self.net[index]
            hidden = layer(hidden,variable_index) if isinstance(layer,PerVariableLinear) else layer(hidden)
        return self.net[-1](hidden,variable_index)
