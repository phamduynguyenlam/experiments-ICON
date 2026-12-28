"""Equivalence to the pre-optimization network and graph buffer/RNG contracts."""
import copy
import itertools
import pytest
import torch

from utils.continuous_policy import ContinuousARPolicy

DEVICES=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
DOMAINS=[(2,)*128,(2,)*256,(3,)*128,(3,)*256,(5,)*128,(2,)*21+(3,)*5]

def reference(p,x):
    b=p.backbone
    raw=b.forward_reference(x,b.prefix_visibility.expand(len(x),-1,-1),
                            b.variable_indices.expand(len(x),-1))
    return p._action_logits(raw,b.variable_indices).log_softmax(-1)

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('sizes',DOMAINS)
@pytest.mark.parametrize('layers',[0,1,2])
@pytest.mark.parametrize('mix',[0.,.01])
def test_masked_gemm_logits_gradients_and_update(device,sizes,layers,mix):
    torch.manual_seed(123)
    p=ContinuousARPolicy(len(sizes),hidden=5,layers=layers,action_sizes=sizes,uniform_mix=mix).to(device)
    q=copy.deepcopy(p)
    keys=set(p.state_dict());count=sum(t.numel() for t in p.parameters())
    x=torch.stack([torch.randint(k,(2,),device=device) for k in sizes],1)
    u=torch.empty(2,0,device=device)
    actual=p.action_logits(x,u).log_softmax(-1); expected=reference(q,x)
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
    chosen=actual.gather(-1,x[:,:,None]).squeeze(-1).sum(-1,dtype=torch.float64)
    target=expected.gather(-1,x[:,:,None]).squeeze(-1).sum(-1,dtype=torch.float64)
    torch.testing.assert_close(p.log_prob(x,u),target,atol=1e-5,rtol=3e-5)
    (-chosen.mean()/len(sizes)).backward();(-target.mean()/len(sizes)).backward()
    for a,b in zip(p.parameters(),q.parameters()):
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad,b.grad,atol=1e-7,rtol=2e-4)
    torch.optim.Adam(p.parameters(),lr=.001).step()
    torch.optim.Adam(q.parameters(),lr=.001).step()
    for a,b in zip(p.parameters(),q.parameters()):
        torch.testing.assert_close(a,b,atol=3e-6,rtol=1e-4)
    assert set(p.state_dict())==keys and sum(t.numel() for t in p.parameters())==count

@pytest.mark.parametrize('n',[3,4])
@pytest.mark.parametrize('mix',[0.,.01])
@pytest.mark.parametrize('device',DEVICES)
def test_inverse_cdf_joint_distribution(n,mix,device):
    sizes=(2,3,5,2)[:n]
    p=ContinuousARPolicy(n,hidden=5,layers=2,action_sizes=sizes,uniform_mix=mix).to(device)
    space=torch.tensor(list(itertools.product(*(range(k) for k in sizes))),device=device)
    expected=p.log_prob(space,torch.empty(len(space),0,device=device)).exp().detach()
    torch.testing.assert_close(expected.sum(),expected.new_tensor(1.))
    count=16000
    x=p.sample_fast(torch.empty(count,0,device=device),generator=torch.Generator(device=device).manual_seed(20))
    assert ((x>=0)&(x<torch.tensor(sizes,device=device))).all()
    observed=torch.stack([(x==s).all(1).double().mean() for s in space])
    assert ((observed-expected).abs()<6*(expected*(1-expected)/count).sqrt()+2/count).all()

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('sizes',[None,(2,3,5,2)])
@pytest.mark.parametrize('mix',[0.,.01])
def test_graph_updated_parameters_rng_and_output_lifetime(sizes,mix):
    p=ContinuousARPolicy(4,hidden=5,layers=2,action_sizes=sizes,uniform_mix=mix).cuda()
    u=torch.empty(64,0,device='cuda');g=torch.Generator(device='cuda').manual_seed(123)
    state=g.get_state()
    x,logs=p.sample_fast(u,True,generator=g)
    assert all(v is not None for v in p._sampling_graphs.values())
    g.set_state(state)
    eager,elogs=p.sample_eager(u,True,generator=g)
    assert torch.equal(x,eager)
    torch.testing.assert_close(logs,elogs)
    saved=x.clone(); loss=-p.log_prob_trusted(x,u).mean()
    other=p.sample_fast(u,True,generator=g)[0]
    assert not torch.equal(other,x) and torch.equal(saved,x)
    ids=[id(v[0]) for v in p._sampling_graphs.values()]
    loss.backward();torch.optim.Adam(p.parameters(),lr=.01).step()
    new,nlogs=p.sample_fast(u,True,generator=g)
    paired=p.log_prob(new,u)
    torch.testing.assert_close(nlogs.sum(-1,dtype=torch.float64),paired,atol=2e-6,rtol=2e-5)
    assert ids==[id(v[0]) for v in p._sampling_graphs.values()]
    duplicate=copy.deepcopy(p)
    assert '_sampling_graphs' not in duplicate.__dict__
    torch.testing.assert_close(duplicate.log_prob(x,u),p.log_prob(x,u))
    # A large parameter change must be seen by the same graph, not a cached weight.
    with torch.no_grad():p.backbone.net[-1].bias[:,1].add_(10.)
    new,nlogs=p.sample_fast(u,True,generator=g)
    torch.testing.assert_close(nlogs.sum(-1,dtype=torch.float64),p.log_prob(new,u),atol=3e-6,rtol=2e-5)

def test_external_inputs_still_validate():
    p=ContinuousARPolicy(3,action_sizes=(2,3,2))
    with pytest.raises(ValueError):p.log_prob(torch.tensor([[0,3,0]]),torch.empty(1,0))

