"""Same-generation PPO oracle."""
import pytest
import torch

from utils.loss import per_bit_surrogate_loss


@pytest.mark.parametrize('clipping',[False,True])
def test_same_generation_surrogate_value_and_gradient(clipping):
    def categorical(probability):
        p = torch.tensor(probability,dtype=torch.double)
        return torch.stack((1-p,p),dim=-1).log().requires_grad_()

    live = categorical([[.6,.3],[.7,.4]])
    old = categorical([[.2,.5],[.7,.8]])
    actions = torch.tensor([[1,0],[0,1]])
    advantage = torch.tensor([1.,-1.],dtype=torch.double,requires_grad=True)
    loss,info = per_bit_surrogate_loss(live,old,actions,advantage,kl_coef=.7,
                                     entropy_coef=.01,clipping=clipping,clip_epsilon=.2)
    ratio = (live.exp()/old.detach().exp()).gather(-1,actions.unsqueeze(-1)).squeeze(-1)
    signed = advantage.detach()[:,None]
    weighted = ratio*signed
    if clipping:
        weighted = torch.minimum(weighted,ratio.clamp(.8,1.2)*signed)
    kl = (old.detach().exp()*(old.detach()-live)).sum(-1).mean()
    expected = -weighted.mean()+.7*kl+.01*(live.exp()*live).sum(-1).mean()
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(info['ratio_mean'],ratio.mean())
    torch.testing.assert_close(info['ratio_max'],ratio.max())
    torch.testing.assert_close(info['kl'],kl)
    actual_grad = torch.autograd.grad(loss,(live,old,advantage),allow_unused=True)
    assert actual_grad[1:]==(None,None)
    torch.testing.assert_close(actual_grad[0],torch.autograd.grad(expected,live)[0])
