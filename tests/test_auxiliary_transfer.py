"""Lifecycle, FE, rollback and checkpoint checks for the auxiliary add-on."""
import csv
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest
import torch

from auxiliary_transfer.config import AuxiliaryTransferConfig
from auxiliary_transfer.runner import train
from auxiliary_transfer.checkpoints import load_checkpoint
from auxiliary_transfer.cli import main
from utils.checkpoints import load_checkpoint as load_olco_checkpoint
from utils.olco_utils import make_policy


def small(**overrides):
    settings=dict(problem='qubo',n=6,epistasis=1,instance='0',budget=12,batch_size=4,
        hidden=5,layers=1,ppo_epochs=1,sequential_nll_epochs=2,classifier_warmup_fe=4,
        classifier_steps=1,classifier_batch_size=4,teacher_candidates=8,aux_steps=2,
        aux_samples=8,aux_refresh_every=1,aux_anchors=3,aux_kl_samples=3,
        aux_validation_samples=8,device='cpu',save_every=2,seed=1)
    settings.update(overrides)
    return AuxiliaryTransferConfig(**settings).validate()


def _rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def test_two_phases_spend_only_q_evaluations_and_no_leak():
    with TemporaryDirectory(prefix='olco-aux-test-') as directory:
        out=Path(directory)/'run'
        result=train(small(out=str(out)))
        rows=_rows(out/'metrics.csv')
        assert result['fe']==12 and len(rows)==3
        assert [int(row['objective_evaluations']) for row in rows]==[4,8,12]
        assert rows[0]['aux_status']=='warmup'
        assert rows[1]['aux_status']=='main'
        assert rows[0]['transfer_classifier_past_fe']=='0'
        assert rows[1]['transfer_classifier_past_fe']=='4'
        assert all(row['additional_oracle_calls']=='0' for row in rows)
        assert all('teacher_audit_oracle_evaluations_total' not in row for row in rows)
        assert rows[1]['sequential_ppo_updates']=='0'
        assert rows[1]['sequential_nll_updates']=='2'
        assert rows[1]['aux_initialized']=='True'
        assert rows[2]['aux_initialized']=='True'
        _,payload=load_checkpoint(out/'checkpoint.pt')
        assert payload['classifier_teacher']['past_fe']==12
        assert payload['aux_initialized']
        assert payload['algorithm']=='auxiliary-ct-nll'
        with pytest.raises(ValueError):
            load_olco_checkpoint(out/'checkpoint.pt')


def test_rollback_restores_p_and_optimizer_state():
    with TemporaryDirectory(prefix='olco-aux-rollback-') as directory:
        out=Path(directory)/'run'
        train(small(out=str(out),budget=8,aux_max_prefix_kl=0.,aux_steps=3))
        rows=_rows(out/'metrics.csv')
        assert rows[1]['aux_steps_attempted']=='1'
        assert rows[1]['aux_steps_rejected']=='1'
        assert rows[1]['aux_steps_accepted']=='0'
        _,payload=load_checkpoint(out/'checkpoint.pt')
        assert not payload['aux_optimizer']['state']


def test_resume_matches_uninterrupted_q_p_and_dual(monkeypatch):
    import environment.continuous_runner as runner
    with TemporaryDirectory(prefix='olco-aux-resume-') as directory:
        base=Path(directory)
        config=small(out=str(base/'full'),budget=16)
        full=train(config)
        save=runner.save_checkpoint
        def interrupt(path,payload):
            save(path,payload)
            if payload['step']==2:
                raise InterruptedError('boundary checkpoint')
        with monkeypatch.context() as patch:
            patch.setattr(runner,'save_checkpoint',interrupt)
            with pytest.raises(InterruptedError):
                train(replace(config,out=str(base/'interrupted')))
        _,payload=load_checkpoint(base/'interrupted'/'checkpoint.pt')
        resumed=train(replace(config,out=str(base/'resumed')),payload)
        assert resumed['fe']==full['fe'] and resumed['best_solution']==full['best_solution']
        _,expected=load_checkpoint(base/'full'/'checkpoint.pt')
        _,actual=load_checkpoint(base/'resumed'/'checkpoint.pt')
        for name in ('policy','aux_policy'):
            for key in expected[name]:
                torch.testing.assert_close(expected[name][key],actual[name][key],rtol=0,atol=0)
        assert expected['aux_dual']==actual['aux_dual']
        assert expected['classifier_teacher']['past_fe']==actual['classifier_teacher']['past_fe']==16
        for key in expected['classifier_teacher']['model']:
            torch.testing.assert_close(expected['classifier_teacher']['model'][key],
                                       actual['classifier_teacher']['model'][key],rtol=0,atol=0)


def test_p_initializes_at_first_ready_q_and_is_not_copied_again(monkeypatch):
    import auxiliary_transfer.strategy as module
    from copy import deepcopy
    captured=[]
    def no_aux(*args):
        return dict(aux_steps_attempted=0,aux_steps_accepted=0,aux_steps_rejected=0,
                    aux_refreshes=0,aux_stop_reason='test')
    def move_q(policy,*args):
        captured.append(deepcopy(module._test_strategy.aux_policy.state_dict()))
        with torch.no_grad():
            next(policy.parameters()).add_(.01)
        return dict(policy_loss=0.,q_prefix_kl=0.,q_grad_norm=0.)
    with TemporaryDirectory(prefix='olco-aux-init-') as directory:
        monkeypatch.setattr(module,'train_auxiliary',no_aux)
        monkeypatch.setattr(module,'train_primary',move_q)
        original=module.AuxiliaryConditionalOLCO.__init__
        def remember(self,*args):
            original(self,*args)
            module._test_strategy=self
        monkeypatch.setattr(module.AuxiliaryConditionalOLCO,'__init__',remember)
        try:
            train(small(out=str(Path(directory)/'run'),budget=12))
        finally:
            del module._test_strategy
        assert len(captured)==2
        for key in captured[0]:
            torch.testing.assert_close(captured[0][key],captured[1][key],rtol=0,atol=0)


def test_rejects_cross_latent_audit_and_other_objectives():
    with pytest.raises(ValueError):
        small(latent_dim=4)
    with pytest.raises(ValueError):
        small(teacher_audit=True)
    with pytest.raises(ValueError):
        small(classifier_min_distance=1)
    with pytest.raises(ValueError):
        small(aux_samples=0)
    with pytest.raises(SystemExit):
        main(['--algorithm','sequential-ct-nll'])


@pytest.mark.parametrize('problem,n,alphabet',[
    ('nk3',4,3),('nasbench101',26,3)])
def test_auxiliary_policy_sampling_respects_mixed_actions(problem,n,alphabet):
    config=small(problem=problem,n=n,instance='0')
    policy=make_policy(config,alphabet,'cpu')
    from auxiliary_transfer.teacher import sample_policy
    from auxiliary_transfer.proposal import joint_log_prob
    panel=sample_policy(policy,4,torch.Generator().manual_seed(9))
    sizes=policy.action_sizes
    assert all(0<=int(action)<sizes[column] for row in panel for column,action in enumerate(row))
    assert torch.isfinite(joint_log_prob(policy,panel,2)).all()


def test_p_and_q_steps_do_not_update_other_networks():
    from copy import deepcopy
    from auxiliary_transfer.trainer import train_auxiliary,train_primary
    from auxiliary_transfer.proposal import empty_context
    from auxiliary_transfer.teacher import sample_policy
    from utils.continuous_policy import ContinuousARPolicy
    q=ContinuousARPolicy(3,latent_dim=0,hidden=5,layers=1)
    p=deepcopy(q)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias=torch.nn.Parameter(torch.tensor(.2))
        def panel_logits(self,candidates,anchors,margin):
            return self.bias+(candidates[:,0][None,:]-anchors[:,0][:,None]).float()
    class Classifier:
        model=Model()
        margin=0.
        s0=1.
    classifier=Classifier()
    config=small(n=3,aux_steps=1,aux_max_prefix_kl=1.,aux_min_is_ess_fraction=.01,
                 teacher_candidates=4,sequential_nll_epochs=1)
    X=sample_policy(q,4,torch.Generator().manual_seed(3))
    anchors=sample_policy(q,3,torch.Generator().manual_seed(4))
    reference=sample_policy(p,3,torch.Generator().manual_seed(5))
    with torch.no_grad():
        old_p=p.action_logits(reference,empty_context(3,p,'cpu')).log_softmax(-1)
        old_q=q.action_logits(X,empty_context(4,q,'cpu')).log_softmax(-1)
    q_before=deepcopy(q.state_dict())
    c_before=deepcopy(classifier.model.state_dict())
    train_auxiliary(p,torch.optim.Adam(p.parameters(),lr=.001),classifier,anchors,reference,
                    old_p,.5,1.,config,torch.Generator().manual_seed(6))
    for key in q_before:
        torch.testing.assert_close(q.state_dict()[key],q_before[key],rtol=0,atol=0)
    for key in c_before:
        torch.testing.assert_close(classifier.model.state_dict()[key],c_before[key],rtol=0,atol=0)
    p_before=deepcopy(p.state_dict())
    train_primary(q,torch.optim.Adam(q.parameters(),lr=.001),X,old_q,X,
                  torch.full((4,),.25),config)
    for key in p_before:
        torch.testing.assert_close(p.state_dict()[key],p_before[key],rtol=0,atol=0)
    for key in c_before:
        torch.testing.assert_close(classifier.model.state_dict()[key],c_before[key],rtol=0,atol=0)
