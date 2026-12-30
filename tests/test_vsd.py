import csv
import json
import numpy as np
import pytest
import torch

pytest.importorskip('botorch')
pytest.importorskip('polyleven')
from baseline.vsd.policy_adapter import ICONSearchDistribution, MeanFieldSearchDistribution, UniformPrior
from baseline.vsd.adapter import run
from baseline.vsd.config import parse_args
from baseline.vsd.compat import ExpMAStoppingCriterion


def test_policy_joint_likelihood_and_gradient():
    policy=ICONSearchDistribution(3,hidden=4,layers=1,action_sizes=(2,2,3))
    samples=policy.sample(torch.Size([20]))
    assert samples.shape==(20,3)
    assert (samples<torch.tensor([2,2,3])).all()
    space=torch.cartesian_prod(torch.arange(2),torch.arange(2),torch.arange(3))
    total=policy.log_prob(space).exp().sum()
    torch.testing.assert_close(total,torch.ones_like(total))
    (-policy.log_prob(samples).mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.parameters())


@pytest.mark.parametrize('policy', ['ar','mf'])
@pytest.mark.parametrize('prior', ['learned','uniform'])
@pytest.mark.parametrize('early', [True,False,'mixed'])
def test_vsd_exact_fe_partial_batch_and_no_oracle_training(tmp_path,monkeypatch,capsys,policy,prior,early):
    class Objective:
        alphabet_size=2
        instance_id='test'
        instance_metadata={}
        calls=[]
        def evaluate(self,X):
            self.calls.append(len(X))
            return X.float().sum(-1)
    objective=Objective()
    monkeypatch.setattr('baseline.vsd.adapter.make_benchmark',lambda config:objective)
    from baseline.vsd import adapter
    received={}
    for name in ('fit_ml','fit_cpe','generate_candidates_reinforce'):
        original=getattr(adapter,name)
        def capture(*args,_name=name,_original=original,**kwargs):
            received[_name]=kwargs
            return _original(*args,**kwargs)
        monkeypatch.setattr(adapter,name,capture)
    args=parse_args(['--policy',policy,'--prior',prior,'--n','4','--budget','17','--initial-samples','10','--batch-size','5',
                     '--prior-steps','2','--cpe-steps','2','--search-steps','2',
                     '--gradient-samples','4','--out',str(tmp_path/'run')]
                    + (['--no-search-early-stopping'] if early=='mixed' else
                       [] if early else ['--no-early-stopping']))
    result=run(args)
    for name,batch,decay,optimizer in (
        ('fit_ml',64,1e-4,torch.optim.AdamW),
        ('fit_cpe',32,1e-6,torch.optim.AdamW),
        ('generate_candidates_reinforce',None,0.,torch.optim.Adam)):
        if name=='fit_ml' and prior=='uniform':
            assert name not in received
            continue
        assert received[name].get('batch_size')==batch
        assert received[name]['optimizer_options']=={'lr':.001,'weight_decay':decay}
        assert received[name]['optimizer'] is optimizer
        stage={'fit_ml':'prior','fit_cpe':'cpe','generate_candidates_reinforce':'search'}[name]
        assert received[name]['stop_options']['early_stopping']==getattr(args,f'{stage}_early_stopping')
    assert objective.calls==[10,5,2]
    assert result['fe']==result['objective_evaluations']==17
    assert capsys.readouterr().out==(tmp_path/'run/metrics.txt').read_text()
    rows=list(csv.DictReader((tmp_path/'run/vsd.csv').open()))
    assert len(rows)==2 and all(int(row['search_steps'])==2 for row in rows)
    metrics=list(csv.DictReader((tmp_path/'run/metrics.csv').open()))
    assert [int(row['fe']) for row in metrics] == [10,15,17]
    assert float(metrics[-1]['duplicate_rate']) == float(rows[-1]['duplicate_rate'])
    assert int(metrics[-1]['unique_solutions']) + int(metrics[-1]['duplicates']) == 17
    assert all(int(row['cpe_steps'])==2 and int(row['prior_steps'])==(0 if prior=='uniform' else 2) for row in rows)
    if prior=='uniform':
        assert all(float(row['prior_seconds'])==0 for row in rows)
    config=json.loads((tmp_path/'run/config.json').read_text())
    assert config['prior']==('uniform' if prior=='uniform' else 'learned-frozen-initial-data')
    assert config['search_initialization']==('network-initialization' if prior=='uniform' else 'fit-ml-initial-evaluated-data')
    assert config['policy']==policy
    assert 'early_stopping' not in config
    assert config['search_early_stopping']==(False if early=='mixed' else early)
    assert config['cpe_early_stopping']==(True if early=='mixed' else early)
    assert config['algorithm']==('VSD-MF' if policy=='mf' else 'VSD')


def test_mean_field_normalization_masking_and_gradient():
    policy=MeanFieldSearchDistribution((2,2,3))
    samples=policy.sample(torch.Size([2,20]))
    assert samples.shape==(2,20,3)
    assert (samples<torch.tensor([2,2,3])).all()
    space=torch.cartesian_prod(torch.arange(2),torch.arange(2),torch.arange(3))
    torch.testing.assert_close(policy.log_prob(space).exp().sum(),torch.tensor(1.))
    expected=policy._construct_q().base_dist.log_prob(samples).sum(-1)
    torch.testing.assert_close(policy.log_prob(samples),expected)
    (-policy.log_prob(samples).mean()).backward()
    assert torch.isfinite(policy.phi.grad).all() and policy.phi.grad.abs().sum()>0
    assert (policy.phi.grad[~policy.allowed]==0).all()


def test_uniform_prior_joint_mass_mixed_categories():
    prior=UniformPrior((2,2,3))
    space=torch.cartesian_prod(torch.arange(2),torch.arange(2),torch.arange(3))
    logs=prior.log_prob(space)
    torch.testing.assert_close(logs,torch.full((12,),-np.log(12),dtype=torch.float64))
    assert logs.exp().sum().item()==pytest.approx(1.)
    assert prior.log_prob(space.reshape(2,6,3)).shape==(2,6)
    assert not logs.requires_grad and not list(prior.parameters())


def test_fixed_step_stopping_ignores_constant_converged_loss():
    fixed=ExpMAStoppingCriterion(maxiter=30,early_stopping=False)
    normal=ExpMAStoppingCriterion(maxiter=30)
    value=torch.tensor(1.)
    assert [fixed.evaluate(value) for _ in range(30)]==[False]*29+[True]
    assert next(i for i in range(1,31) if normal.evaluate(value))<30


def test_upstream_default_stopping_configuration():
    args=parse_args([])
    assert (args.prior_steps,args.prior_window)==(20000,200)
    assert (args.cpe_steps,args.cpe_window)==(50,2000)
    assert (args.search_steps,args.search_window,args.gradient_samples)==(50,3000,512)
    assert (args.prior_batch_size,args.cpe_batch_size)==(64,32)
    assert (args.prior_weight_decay,args.cpe_weight_decay,args.search_weight_decay)==(1e-4,1e-6,0.)
    criterion=ExpMAStoppingCriterion(maxiter=50,n_window=20)
    assert [criterion.evaluate(torch.tensor(1.)) for _ in range(20)]==[False]*20
    assert criterion.evaluate(torch.tensor(1.))


def test_stage_flags_override_legacy_alias_in_any_order():
    for flags in (['--no-early-stopping','--cpe-early-stopping'],
                  ['--cpe-early-stopping','--no-early-stopping']):
        args=parse_args(flags)
        assert args.cpe_early_stopping
        assert not args.prior_early_stopping and not args.search_early_stopping
    args=parse_args([])
    assert args.prior_early_stopping and args.cpe_early_stopping and args.search_early_stopping


@pytest.mark.parametrize('policy',['ar','mf'])
def test_vsd_graph_coloring_categorical_end_to_end(tmp_path,policy,capsys):
    graph=tmp_path/'triangle.col'
    graph.write_text('p edge 3 3\ne 1 2\ne 2 3\ne 1 3\n')
    out=tmp_path/'run'
    args=parse_args(['--problem','graph-coloring','--n','3','--colors','3',
                     '--instance','0','--instance-path',str(graph),'--policy',policy,
                     '--prior','uniform','--budget','17','--initial-samples','10',
                     '--batch-size','5','--hidden','4','--cpe-steps','2',
                     '--search-steps','2','--gradient-samples','4','--out',str(out)])
    result=run(args)
    assert result['fe']==result['objective_evaluations']==17
    assert -3<=result['best']<=0
    config=json.loads((out/'config.json').read_text())
    assert config['colors']==3 and config['problem']=='graph-coloring'
    assert 'triangle' in config['instance_id']
    rows=list(csv.DictReader((out/'vsd.csv').open()))
    assert len(rows)==2 and all(int(row['prior_steps'])==0 for row in rows)
