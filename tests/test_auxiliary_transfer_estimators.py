"""Exact small-support checks for the p proposal and finite teacher panel."""
from itertools import product
import math

import pytest
import torch

from auxiliary_transfer.proposal import proposal_terms
from auxiliary_transfer.teacher import teacher_panel, candidate_utility


@pytest.mark.parametrize('sizes',[(2,2,2),(2,3)])
def test_exact_support_collision_quality_and_gradients(sizes):
    support=list(product(*(range(size) for size in sizes)))
    m=len(support)
    old_logits=torch.linspace(-.8,.9,m,dtype=torch.double)
    live_logits=torch.linspace(.6,-.3,m,dtype=torch.double).requires_grad_()
    old=torch.softmax(old_logits,0)
    live=torch.softmax(live_logits,0)
    utility=torch.linspace(.1,.9,m,dtype=torch.double)
    # Exact proposal expectation; weighted sum must equal the finite-support target.
    logp=live.log()
    logpb=old.log()
    collision=(old*(2*logp-logpb).exp()).sum()
    quality=(old*(logp-logpb).exp()*utility).sum()
    torch.testing.assert_close(collision,live.square().sum())
    torch.testing.assert_close(quality,(live*utility).sum())
    exact=(live.square().sum().log()/len(sizes))-(live*utility).sum()
    old_gradient=torch.autograd.grad(exact,live_logits,retain_graph=True)[0]
    formula=(2*logp-logpb).exp().mul(old).sum().log()/len(sizes) \
             -(old*(logp-logpb).exp()*utility).sum()
    formula_gradient=torch.autograd.grad(formula,live_logits)[0]
    torch.testing.assert_close(formula_gradient,old_gradient,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('sizes',[(2,2,2),(2,3)])
def test_implemented_estimator_matches_exact_uniform_support(sizes):
    m=math.prod(sizes)
    logits=torch.linspace(-.4,.7,m,dtype=torch.double,requires_grad=True)
    probabilities=logits.softmax(0)
    utility=torch.linspace(.05,.95,m,dtype=torch.double)
    log_old=torch.full((m,),-math.log(m),dtype=torch.double)
    loss,diagnostics=proposal_terms(probabilities.log(),log_old,utility,
                                    len(sizes),.4,1.,1.)
    expected=probabilities.square().sum().log()/len(sizes) \
             +.4-(probabilities*utility).sum()
    torch.testing.assert_close(loss,expected,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(diagnostics['aux_quality_is'],(probabilities*utility).sum())
    torch.testing.assert_close(torch.autograd.grad(loss,logits,retain_graph=True)[0],
                               torch.autograd.grad(expected,logits)[0],rtol=1e-12,atol=1e-12)


def test_collision_factor_two_is_required_at_equal_policies():
    logits=torch.tensor([-.7,.2,.9],dtype=torch.double,requires_grad=True)
    logp=logits.log_softmax(0)
    baseline=logp.detach()
    proposal=baseline.exp()
    correct=(proposal*(2*logp-baseline).exp()).sum().log()
    wrong=(proposal*(logp-baseline).exp()).sum().log()
    grad_correct=torch.autograd.grad(correct,logits,retain_graph=True)[0]
    grad_wrong=torch.autograd.grad(wrong,logits)[0]
    assert grad_correct.norm()>1e-4
    torch.testing.assert_close(grad_wrong,torch.zeros_like(grad_wrong),atol=1e-12,rtol=0)


def test_multi_step_proposal_denominator_stays_frozen():
    old=torch.tensor([.2,.3,.5],dtype=torch.double).log()
    utility=torch.tensor([.2,.4,.8],dtype=torch.double)
    for logits in ([.1,.5,.2],[.8,-.2,-.3]):
        current=torch.tensor(logits,dtype=torch.double).log_softmax(0)
        _,diagnostics=proposal_terms(current,old,utility,3,.5,1.,1.)
        expected=(2*current-old).logsumexp(0)-math.log(3)
        torch.testing.assert_close(diagnostics['aux_log_collision_train'],expected)
        assert not torch.allclose(expected,current.logsumexp(0)-math.log(3))


def test_teacher_cancellation_and_duplicate_multiplicity(monkeypatch):
    import auxiliary_transfer.teacher as teacher
    draws=torch.tensor([[1,0],[1,0],[0,1]],dtype=torch.long)
    monkeypatch.setattr(teacher,'sample_policy',lambda *args:draws)
    class Model:
        def panel_logits(self,candidates,anchors,margin):
            return torch.zeros(len(anchors),len(candidates))
    class Classifier:
        model=Model()
        margin=0.
        s0=1.
    panel,weights,metrics=teacher_panel(Classifier(),object(),draws[:2],3,0.,None,set())
    torch.testing.assert_close(weights,torch.full((3,),1/3,dtype=torch.double))
    assert metrics['teacher_pool_unique']==2
    assert weights[:2].sum().item()==pytest.approx(2/3)


def test_candidate_anchor_orientation():
    class Model:
        def panel_logits(self,candidates,anchors,margin):
            return (candidates[:,0][None,:]-anchors[:,0][:,None]).float()*10
    class Classifier:
        model=Model()
        margin=0.
        s0=1.
    anchors=torch.tensor([[0],[1]])
    candidates=torch.tensor([[0],[1]])
    utility=candidate_utility(Classifier(),candidates,anchors)
    assert utility.shape==(2,)
    assert utility[1]>utility[0]
