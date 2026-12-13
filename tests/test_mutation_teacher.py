"""Mutation teacher on the evaluated batch for simultaneous and sequential CT-NLL."""
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from conditional_transfer.improvement_teacher import SampledTeacherContext, mutation_pool
from environment.runner import train
from main import Config
from utils.icon_utils import make_policy
from utils.checkpoints import load_checkpoint


def _config(algorithm='sequential-ct-nll', **changes):
    values=dict(algorithm=algorithm,problem='qubo',n=8,epistasis=1,instance='0',
        hidden=5,layers=1,budget=12,batch_size=4,ppo_epochs=2,sequential_nll_epochs=2,
        classifier_steps=1,classifier_batch_size=6,classifier_warmup_fe=4,
        teacher_prior='mutation',teacher_candidates=12,teacher_mutation_eps=.05,
        classifier_min_distance=6,teacher_audit=False,device='cpu',seed=1)
    values.update(changes)
    return Config(**values).validate()


def test_mutation_draws_from_evaluated_anchors_with_valid_categorical_actions():
    anchors=torch.tensor([[0,0,0],[1,2,3]])
    sizes=(2,3,4)
    zero,sources,bases=mutation_pool(anchors,sizes,100,0.,torch.Generator().manual_seed(4))
    torch.testing.assert_close(zero,bases)
    torch.testing.assert_close(bases,anchors[sources])
    all_redrawn,sources,bases=mutation_pool(anchors,sizes,100,1.,torch.Generator().manual_seed(4))
    assert all(0<=int(value)<sizes[j] for row in all_redrawn for j,value in enumerate(row))
    changed=(all_redrawn!=bases).sum().item()
    assert 0<changed<all_redrawn.numel()  # Uniform redraw may return the original action.


def test_fixed_six_selects_six_distinct_uniform_positions(monkeypatch):
    import conditional_transfer.improvement_teacher as teacher
    anchors=torch.zeros(2,12,dtype=torch.long)
    with monkeypatch.context() as patch:
        patch.setattr(teacher,'_uniform_solutions',lambda count,sizes,device,rng:
                      torch.ones(count,len(sizes),device=device,dtype=torch.long))
        draws,_,bases=mutation_pool(anchors,(2,)*12,3000,.05,
            torch.Generator().manual_seed(3),mode='fixed-six')
        assert ((draws!=bases).sum(1)==6).all()
        assert ((draws!=bases).float().mean(0)-.5).abs().max()<.04
    draws,_,bases=mutation_pool(anchors,(2,)*12,3000,.05,
        torch.Generator().manual_seed(3),mode='fixed-six')
    assert (draws!=bases).sum(1).double().mean().item()==pytest.approx(3.,abs=.1)
    assert ((draws!=bases).sum(1)<=6).all()


@pytest.mark.parametrize('algorithm',['sequential-ct-nll','classifier-ct-nll'])
def test_fixed_six_smoke(algorithm):
    with TemporaryDirectory(prefix='icon-fixed-six-smoke-') as directory:
        out=Path(directory)/'run'
        config=_config(algorithm,out=str(out),teacher_mutation_mode='fixed-six')
        assert 'teacher_mutation_eps' not in config.to_dict()
        assert config.to_dict()['teacher_mutation_mode']=='fixed-six'
        result=train(config)
        with (out/'metrics.csv').open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert result['fe']==12
        assert rows[1]['teacher_mutation_selected_positions']=='6'
        assert rows[1]['teacher_mutation_epsilon']==''
        assert 0<=float(rows[1]['teacher_mutation_hamming_mean'])<=6


def test_panel_weights_use_classifier_and_keep_duplicate_mutations():
    cfg=_config(teacher_mutation_eps=0.)
    anchors=torch.tensor([[0]*8,[1]*8],dtype=torch.long)
    class Model:
        def panel_logits(self,pool,anchors,margin,**kwargs):
            return (pool.sum(1)[None,:]-anchors.sum(1)[:,None]).float()
    class Classifier:
        config=cfg
        action_sizes=(2,)*8
        margin=0.
        s0=1.
        adaptive_margin=False
        known_fitness={}
        model=Model()
        def observe_panel(self,pool,anchors):
            pass
        def distance_inputs(self):
            return {}
    policy=make_policy(cfg,2,'cpu')
    panel=SampledTeacherContext.prepare(Classifier(),policy,anchors,None,
        torch.Generator().manual_seed(2),torch.Generator().manual_seed(3))
    assert panel.pool.shape==(12,8)
    assert set(tuple(row) for row in panel.pool.tolist())=={(0,)*8,(1,)*8}
    assert panel.metrics['teacher_pool_unique']==2
    assert panel.metrics['teacher_mutation_hamming_mean']==0
    torch.testing.assert_close(panel.weights.sum(1),torch.ones(2,dtype=torch.double))
    logits=Model().panel_logits(panel.pool,anchors,0.)
    expected=torch.softmax(cfg.teacher_score_power*logits.sigmoid().double(),1)
    torch.testing.assert_close(panel.weights,expected)


@pytest.mark.parametrize('algorithm',['sequential-ct-nll','classifier-ct-nll'])
@pytest.mark.parametrize('mode',['bernoulli','fixed-six'])
def test_own_anchor_scope_restricts_endpoint_sampling(algorithm,mode,monkeypatch):
    import conditional_transfer.improvement_teacher as teacher
    cfg=_config(algorithm,teacher_mutation_scope='own-anchor',teacher_mutation_mode=mode,
                teacher_candidates=13,batch_size=4)
    anchors=torch.tensor([[0]*8,[1]*8,[0,1]*4,[1,0]*4],dtype=torch.long)
    observed={}
    original=teacher.mutation_pool
    def capture(*args,**kwargs):
        pool,sources,bases=original(*args,**kwargs)
        observed['sources']=sources.cpu()
        torch.testing.assert_close(bases,anchors[sources])
        return pool,sources,bases
    monkeypatch.setattr(teacher,'mutation_pool',capture)
    class Model:
        def panel_logits(self,pool,anchors,margin,**kwargs):
            return torch.zeros(len(anchors),len(pool))
    class Classifier:
        config=cfg
        action_sizes=(2,)*8
        margin=0.
        s0=1.
        adaptive_margin=False
        known_fitness={}
        model=Model()
        def observe_panel(self,pool,anchors): pass
        def distance_inputs(self): return {}
    policy=make_policy(cfg,2,'cpu')
    panel=SampledTeacherContext.prepare(Classifier(),policy,anchors,None,
        torch.Generator().manual_seed(2),torch.Generator().manual_seed(3))
    ownership=observed['sources'][None,:]==torch.arange(len(anchors))[:,None]
    assert panel.metrics['teacher_mutation_candidates_per_anchor_min']==3
    assert panel.metrics['teacher_mutation_candidates_per_anchor_max']==4
    assert torch.count_nonzero(panel.weights[~ownership])==0
    torch.testing.assert_close(panel.weights.sum(1),torch.ones(len(anchors),dtype=torch.double))
    chosen=panel.sample_indices(100,torch.Generator().manual_seed(5))
    assert ownership.gather(1,chosen).all()


@pytest.mark.parametrize('algorithm',['sequential-ct-nll','classifier-ct-nll'])
def test_own_anchor_smoke_preserves_fe(algorithm):
    with TemporaryDirectory(prefix='icon-own-anchor-smoke-') as directory:
        out=Path(directory)/'run'
        result=train(_config(algorithm,out=str(out),teacher_mutation_scope='own-anchor'))
        with (out/'metrics.csv').open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert result['fe']==12
        assert [int(row['objective_evaluations']) for row in rows]==[4,8,12]
        assert rows[1]['teacher_mutation_candidates_per_anchor_min']=='3'
        assert rows[1]['teacher_mutation_candidates_per_anchor_max']=='3'
        assert rows[1]['teacher_status']=='active'


@pytest.mark.parametrize('algorithm',['sequential-ct-nll','classifier-ct-nll'])
def test_mutation_teacher_runs_with_exact_fes_and_distance_penalty(algorithm):
    with TemporaryDirectory(prefix='icon-mutation-smoke-') as directory:
        out=Path(directory)/'run'
        result=train(_config(algorithm,out=str(out)))
        with (out/'metrics.csv').open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert result['fe']==12
        assert [int(row['objective_evaluations']) for row in rows]==[4,8,12]
        assert any(row['teacher_status']=='active' for row in rows[1:])
        assert all(row['teacher_pool_draws']=='12' for row in rows[1:])
        assert all(row['teacher_mutation_epsilon']=='0.05' for row in rows[1:])
        assert all(float(row['teacher_mutation_hamming_mean'])>=0 for row in rows[1:])
        assert rows[1]['transfer_classifier_past_fe']=='4'  # No current-batch leakage.
        assert 'teacher_audit_oracle_evaluations_total' not in rows[1]
        assert 'hamming' in (out/'config.json').read_text(encoding='utf-8').lower()
        if algorithm=='sequential-ct-nll':
            assert rows[1]['sequential_ppo_updates']=='2'
            assert rows[1]['sequential_nll_updates']=='2'
        else:
            assert rows[1]['generator_updates']=='4'


def test_mutation_only_allowed_for_matching_pairwise_teacher():
    for changes in (dict(teacher_proposal='behavior'),dict(classifier_type='threshold'),
                    dict(latent_dim=4),dict(teacher_mutation_eps=-.01),
                    dict(teacher_prior='behavior',teacher_mutation_eps=.2),
                    dict(sequential_teacher='empirical')):
        with pytest.raises(ValueError):
            _config(**changes)
    assert 'teacher_mutation_eps' not in Config(algorithm='sequential-ct-nll').to_dict()
    with pytest.raises(ValueError,match='requires a mutation'):
        Config(algorithm='sequential-ct-nll',teacher_mutation_scope='own-anchor').validate()
    with pytest.raises(ValueError,match='teacher-candidates >= batch-size'):
        _config(teacher_mutation_scope='own-anchor',teacher_candidates=3)


@pytest.mark.parametrize('algorithm',['sequential-ct-nll','classifier-ct-nll'])
def test_mutation_resume_matches_uninterrupted_policy(algorithm,monkeypatch):
    import environment.continuous_runner as runner
    with TemporaryDirectory(prefix='icon-mutation-resume-') as directory:
        base=Path(directory)
        config=_config(algorithm,budget=16,save_every=2,out=str(base/'full'))
        expected=train(config)
        save=runner.save_checkpoint
        def interrupt(path,payload):
            save(path,payload)
            if payload['step']==2:
                raise InterruptedError('test boundary')
        with monkeypatch.context() as patch:
            patch.setattr(runner,'save_checkpoint',interrupt)
            with pytest.raises(InterruptedError):
                train(replace(config,out=str(base/'interrupted')))
        _,payload=load_checkpoint(base/'interrupted'/'checkpoint.pt')
        actual=train(replace(config,out=str(base/'resumed')),payload)
        assert actual['fe']==expected['fe'] and actual['best_solution']==expected['best_solution']
        expected_policy,expected_state=load_checkpoint(base/'full'/'checkpoint.pt')
        actual_policy,actual_state=load_checkpoint(base/'resumed'/'checkpoint.pt')
        for left,right in zip(expected_policy.parameters(),actual_policy.parameters(),strict=True):
            torch.testing.assert_close(left,right,atol=0,rtol=0)
        assert expected_state['classifier_teacher']['past_fe']==actual_state['classifier_teacher']['past_fe']
