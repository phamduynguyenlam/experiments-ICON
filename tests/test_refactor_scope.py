"""Retained ablations and the unconditional policy after removing retired paths."""
import itertools

import pytest
import torch

from conditional_transfer.strategy import ConditionalICON
from main import Config
from utils.icon_utils import make_policy
from environment.runner import train


def small(**changes):
    settings = dict(algorithm='classifier-ct-nll',n=4,epistasis=1,hidden=4,layers=1,
        ppo_epochs=2,sequential_nll_epochs=2,batch_size=4,classifier_warmup_fe=4,
        classifier_steps=2,classifier_batch_size=8,teacher_candidates=8,
        teacher_audit=False,device='cpu')
    settings.update(changes)
    return Config(**settings).validate()


def test_zero_nll_coefficient_runs_only_fresh_ppo(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Teacher or NLL was computed with replay-coef=0')
    monkeypatch.setattr('conditional_transfer.improvement_teacher.SampledTeacherContext.prepare',forbidden)
    monkeypatch.setattr('conditional_transfer.trainer.sampled_endpoint_nll',forbidden)
    strategy=ConditionalICON(small(replay_coef=0),2,'cpu')
    assert strategy.classifier is None
    X=strategy.sample_solutions(4)
    metrics=strategy.updateDistribution(X,X.sum(1).float())
    assert metrics['generator_updates']==2
    assert metrics['teacher_status']=='disabled'
    assert metrics['replay_enabled'] is False
    assert metrics['ppo_actor_loss'] is not None


@pytest.mark.parametrize('algorithm',['replay-ct-nll','classifier-ct-nll','sequential-ct-nll','teacher-nll'])
def test_zero_actor_coefficient_skips_warmup_without_policy_change(algorithm):
    strategy=ConditionalICON(small(algorithm=algorithm,fresh_ppo_coef=0),2,'cpu')
    before={k:v.clone() for k,v in strategy.policy.state_dict().items()}
    X=strategy.sample_solutions(4)
    metrics=strategy.updateDistribution(X,X.sum(1).float())
    assert metrics['generator_updates']==0
    for key,value in before.items():
        torch.testing.assert_close(strategy.policy.state_dict()[key],value,atol=0,rtol=0)


@pytest.mark.parametrize('algorithm',['classifier-ct-nll','sequential-ct-nll'])
def test_nll_still_updates_after_warmup_when_ppo_is_off(algorithm,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('PPO terms/advantages computed while actor is disabled')
    monkeypatch.setattr('conditional_transfer.trainer.fresh_actor_terms',forbidden)
    monkeypatch.setattr('conditional_transfer.trainer.rank_advantages',forbidden)
    strategy=ConditionalICON(small(algorithm=algorithm,fresh_ppo_coef=0),2,'cpu')
    history=torch.tensor(list(itertools.product((0,1),repeat=4)))
    strategy.classifier.observe(history,history.sum(1).float())
    before=[p.detach().clone() for p in strategy.policy.parameters()]
    X=strategy.sample_solutions(4)
    metrics=strategy.updateDistribution(X,X.sum(1).float())
    assert metrics['teacher_status']=='active'
    assert metrics['generator_updates']==2
    assert any(not torch.equal(a,b) for a,b in zip(before,strategy.policy.parameters()))
    if algorithm=='sequential-ct-nll':
        assert metrics['sequential_ppo_updates']==0
        assert metrics['sequential_nll_updates']==2
    else:
        assert metrics['fresh_actor_weighted']==0


def test_fixed_policy_likelihood_matches_rollout_and_normalizes():
    policy=make_policy(small(),2)
    context=torch.empty(16,0)
    X,logs=policy.sample(context,return_action_log_probs=True)
    torch.testing.assert_close(policy.log_prob(X,context),logs.sum(1).double())
    space=torch.tensor(list(itertools.product((0,1),repeat=4)))
    torch.testing.assert_close(policy.log_prob(space,context).exp().sum(),torch.tensor(1.,dtype=torch.double))


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('entropy_coef',[0.,.03])
@pytest.mark.parametrize('categorical',[False,True])
@pytest.mark.parametrize('actor_coef',[0.,1.])
def test_fused_teacher_matches_separate_losses(device,entropy_coef,categorical,actor_coef):
    from copy import deepcopy
    from dataclasses import replace
    from conditional_transfer.improvement_teacher import SampledTeacherContext
    from conditional_transfer.trainer import train_teacher
    from utils.continuous_policy import ContinuousARPolicy

    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    cfg=small(fresh_ppo_coef=actor_coef,ppo_entropy_coef=entropy_coef,likelihood_chunk_size=32)
    sizes=(2,3,2,3) if categorical else (2,)*4
    policy=(ContinuousARPolicy(4,hidden=4,layers=1,action_sizes=sizes).to(device)
            if categorical else make_policy(cfg,2,device)).double()
    reference=deepcopy(policy)
    pool=torch.tensor(list(itertools.product(*(range(size) for size in sizes))),device=device)
    X=pool[:4]
    latent=torch.empty(4,0,device=device,dtype=torch.double)
    old=policy.action_logits(X,latent).log_softmax(-1).detach()
    # Make KL nonzero even on the first step.
    with torch.no_grad():
        next(policy.parameters()).add_(.01)
        reference.load_state_dict(policy.state_dict())
    weights=torch.full((4,len(pool)),1/len(pool),dtype=torch.double)
    panel=SampledTeacherContext(pool,weights,torch.ones(len(pool),dtype=torch.bool),{},
                               torch.arange(4),weights)
    metrics=[]
    for model,config in ((policy,cfg),(reference,replace(cfg,likelihood_chunk_size=8))):
        _,result=train_teacher(model,torch.optim.Adam(model.parameters(),lr=cfg.lr),
            panel,X,latent,old,config,torch.Generator().manual_seed(9),
            torch.Generator().manual_seed(10),rewards=X.sum(1).float())
        metrics.append(result)
    for actual,expected in zip(policy.parameters(),reference.parameters(),strict=True):
        torch.testing.assert_close(actual,expected,rtol=1e-7,atol=1e-9)
    for key in ('policy_loss','kl','ppo_entropy','teacher_selected_score_mean',
                'teacher_selected_novel_count','teacher_train_endpoints_unique'):
        assert metrics[0][key]==pytest.approx(metrics[1][key],rel=1e-7,abs=1e-9)


@pytest.mark.parametrize('entropy_coef',[0.,.03])
def test_skipping_zero_weight_actor_preserves_loss_and_gradient(entropy_coef):
    from conditional_transfer.trainer import _actor_terms
    from utils.loss import fresh_actor_terms,fresh_prefix_kl
    config=small(fresh_ppo_coef=0,ppo_entropy_coef=entropy_coef)
    generator=torch.Generator().manual_seed(5)
    logits=torch.randn(4,4,2,generator=generator,dtype=torch.double,requires_grad=True)
    old=torch.randn(4,4,2,generator=generator,dtype=torch.double).log_softmax(-1)
    actions=torch.randint(2,(4,4),generator=generator)
    live=logits.log_softmax(-1)
    actor,entropy,_,_=fresh_actor_terms(live,old,actions,torch.arange(4.),.2,entropy_coef)
    reference=0*actor+fresh_prefix_kl(live,old,sum_variables=False)-entropy_coef*entropy
    zero,fast_entropy,ratio,fraction=_actor_terms(live,old,actions,None,config)
    actual=zero+fresh_prefix_kl(live,old,sum_variables=False)-entropy_coef*fast_entropy
    assert ratio is None and fraction is None
    torch.testing.assert_close(actual,reference)
    expected_grad,=torch.autograd.grad(reference,logits,retain_graph=True)
    actual_grad,=torch.autograd.grad(actual,logits)
    torch.testing.assert_close(actual_grad,expected_grad)


@pytest.mark.parametrize('settings',[dict(algorithm='teacher-nll',classifier_type='threshold',classifier_signal='rank'),
                                   dict(algorithm='sequential-ct-nll',sequential_teacher='empirical')])
def test_retained_control_modes_run(settings,tmp_path):
    result=train(small(**settings,budget=12,out=str(tmp_path/'run')))
    assert result['fe']==12
    assert not (tmp_path/'run'/'checkpoint.pt').exists()
