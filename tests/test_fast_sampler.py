import itertools

import pytest
import torch
import torch.nn.functional as F

from utils.continuous_policy import ContinuousARPolicy

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('sizes', [None,(2,2,2,2),(2,3,2,3)])
@pytest.mark.parametrize('mix', [0.,.01])
@pytest.mark.parametrize('layers', [0,1,2])
def test_cached_conditionals_and_parameter_gradients(device,sizes,mix,layers):
    torch.manual_seed(31)
    policy=ContinuousARPolicy(4,hidden=5,layers=layers,action_sizes=sizes,uniform_mix=mix).to(device)
    X=torch.tensor([[0,1,1,0],[1,0,0,1]],device=device)
    features=F.one_hot(X,policy.alphabet_size).to(next(policy.parameters()).dtype).flatten(1)
    bias=policy.backbone.sampling_bias()
    cached=torch.stack([policy._action_logits(policy.backbone.sampling_logits(features,j,bias),j)
                        for j in range(4)],1).log_softmax(-1)
    reference=policy.action_logits(X,torch.empty(2,0,device=device)).log_softmax(-1)
    torch.testing.assert_close(cached,reference,atol=2e-6,rtol=2e-5)
    chosen=cached.gather(-1,X[:,:,None]).sum()
    expected=reference.gather(-1,X[:,:,None]).sum()
    params=tuple(policy.parameters())
    a=torch.autograd.grad(chosen,params)
    b=torch.autograd.grad(expected,params)
    for g,h in zip(a,b):
        torch.testing.assert_close(g,h,atol=3e-6,rtol=5e-5)
    for sampler in (policy.sample_fast,policy.sample_reference):
        samples,logs=sampler(torch.empty(30,0,device=device),True,
                             generator=torch.Generator(device=device).manual_seed(9))
        paired=policy.action_logits(samples,torch.empty(30,0,device=device)).log_softmax(-1)
        observed=paired.gather(-1,samples[:,:,None]).squeeze(-1)
        torch.testing.assert_close(logs,observed,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(logs.sum(-1,dtype=torch.float64),
                                   policy.log_prob(samples,torch.empty(30,0,device=device)),atol=5e-6,rtol=2e-5)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('sizes', [None,(2,3,2)])
def test_sampling_distribution_matches_enumerated_joint(device,sizes):
    torch.manual_seed(5)
    policy=ContinuousARPolicy(3,hidden=5,layers=1,action_sizes=sizes,uniform_mix=.01).to(device)
    cards=sizes or (2,2,2)
    space=torch.tensor(list(itertools.product(*(range(k) for k in cards))),device=device)
    probs=policy.log_prob(space,torch.empty(len(space),0,device=device)).exp().detach().cpu()
    torch.testing.assert_close(probs.sum(),torch.tensor(1.,dtype=probs.dtype))
    count=16000
    for sampler in (policy.sample_fast,policy.sample_reference):
        X=sampler(torch.empty(count,0,device=device),generator=torch.Generator(device=device).manual_seed(99)).cpu()
        frequencies=torch.stack([(X==x.cpu()).all(1).double().mean() for x in space])
        assert ((frequencies-probs).abs() < 6*(probs*(1-probs)/count).sqrt()+2/count).all()


def test_sampler_recomputes_bias_and_draws_after_parameter_update():
    policy=ContinuousARPolicy(4,hidden=4,layers=1)
    U=torch.empty(20,0)
    state=set(policy.state_dict())
    _,before=policy.sample_fast(U,True,generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        policy.backbone.net[-1].bias[:,1].add_(2)
    X,logs=policy.sample_fast(U,True,generator=torch.Generator().manual_seed(2))
    paired=policy.action_logits(X,U).log_softmax(-1).gather(-1,X[:,:,None]).squeeze(-1)
    torch.testing.assert_close(logs,paired,atol=2e-6,rtol=2e-5)
    assert not torch.equal(before,logs)
    assert set(policy.state_dict())==state


@pytest.mark.parametrize('n', [128,256])
@pytest.mark.parametrize('device', DEVICES)
def test_large_binary_rollout_matches_teacher_forcing(n,device):
    torch.manual_seed(123)
    policy=ContinuousARPolicy(n,hidden=20,layers=1,uniform_mix=.01).to(device)
    U=torch.empty(10,0,device=device)
    X,logs=policy.sample_fast(U,True,generator=torch.Generator(device=device).manual_seed(77))
    scored=policy.action_logits(X,U).log_softmax(-1).gather(-1,X[:,:,None]).squeeze(-1)
    torch.testing.assert_close(logs,scored,atol=2e-6,rtol=2e-5)
    params=tuple(policy.parameters())
    # Compare gradients of the decomposed first layer against the original path.
    j=n//2
    features=F.one_hot(X,2).to(next(policy.parameters()).dtype).flatten(1)
    raw=policy.backbone.sampling_logits(features,j,policy.backbone.sampling_bias())
    fast=policy._action_logits(raw,j).log_softmax(-1).gather(-1,X[:,j,None]).sum()
    reference=scored[:,j].sum()
    for a,b in zip(torch.autograd.grad(fast,params),torch.autograd.grad(reference,params)):
        torch.testing.assert_close(a,b,atol=4e-6,rtol=8e-5)
