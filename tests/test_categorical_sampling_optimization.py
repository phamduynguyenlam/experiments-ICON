import math
import pytest
import torch
from utils.continuous_policy import ContinuousARPolicy

DEVICES=['cpu']+(['cuda'] if torch.cuda.is_available() else [])

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('sizes',[(3,)*4,(5,)*4,(8,)*4,(2,3,5,2)])
@pytest.mark.parametrize('mix',[0.,.01])
def test_logit_gradient_matches_masked_reference(device,sizes,mix):
    p=ContinuousARPolicy(4,hidden=5,layers=1,action_sizes=sizes,uniform_mix=mix).to(device)
    raw=torch.randn(7,4,max(sizes),device=device,requires_grad=True)
    valid=p.valid_actions
    expected=raw.masked_fill(~valid,-torch.inf).log_softmax(-1)
    if mix:
        mass=math.log(mix)-valid.sum(-1,keepdim=True).to(raw.dtype).log()
        expected=torch.logaddexp(expected.masked_fill(~valid,0.)+math.log1p(-mix),mass).masked_fill(~valid,-torch.inf)
    actual=p._action_logits(raw,p.backbone.variable_indices)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    chosen=torch.zeros(7,4,1,dtype=torch.long,device=device)
    a=torch.autograd.grad(actual.gather(-1,chosen).sum(),raw,retain_graph=True)[0]
    b=torch.autograd.grad(expected.gather(-1,chosen).sum(),raw)[0]
    torch.testing.assert_close(a,b,atol=1e-6,rtol=2e-5)

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('mix',[0.,.01])
def test_boundaries_and_extreme_logits_stay_valid(device,mix):
    sizes=(2,3,5,8)
    p=ContinuousARPolicy(4,hidden=5,layers=0,action_sizes=sizes,uniform_mix=mix).to(device)
    with torch.no_grad():
        p.backbone.net[0].weight.zero_()
        p.backbone.net[0].bias.fill_(-1000.)
        for j,k in enumerate(sizes):p.backbone.net[0].bias[j,k-1]=1000.
        uniforms=torch.tensor([0.,.001,.5,1.-torch.finfo(torch.float32).eps,1.],device=device)[:,None].expand(-1,4)
        x,logs=p._sample_uniforms(uniforms,True)
    assert ((x>=0)&(x<torch.tensor(sizes,device=device))).all()
    expected=p.action_logits(x,torch.empty(len(x),0,device=device)).gather(-1,x[:,:,None]).squeeze(-1)
    torch.testing.assert_close(logs,expected,atol=2e-6,rtol=2e-5)

