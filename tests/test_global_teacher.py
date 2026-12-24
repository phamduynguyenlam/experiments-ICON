from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from conditional_transfer.improvement_teacher import SampledTeacherContext
from environment.runner import train
from main import Config
from plot import ablation_method, panel_method
from utils.icon_utils import make_policy, policy_metadata


def context(config, probabilities, anchors):
    class Model:
        def panel_logits(self, *args, **kwargs):
            return probabilities.logit()

    classifier = SimpleNamespace(config=config, action_sizes=(2,)*4, margin=0., s0=1.,
        model=Model(), known_fitness={}, adaptive_margin=False,
        observe_panel=lambda *args: None, distance_inputs=lambda: {})
    policy = make_policy(config, 2)
    return SampledTeacherContext.prepare(classifier,policy,anchors,None,
        torch.Generator().manual_seed(2),torch.Generator().manual_seed(3))


def test_global_normalizes_pairs_then_marginalizes_candidates():
    config = Config(algorithm='icon-g',n=4,hidden=4,layers=1,teacher_prior='mutation',teacher_candidates=4,
                    teacher_score_power=10.,teacher_conditioning='global').validate()
    scores = torch.tensor([[10,20,80,90],[100,180,140,180],[2,8,15,25]],dtype=torch.double)
    probabilities = (scores.log()/config.teacher_score_power).requires_grad_()
    anchors = torch.tensor([[0,0,0,0],[1,1,1,1],[0,1,0,1]])
    global_panel = context(config,probabilities,anchors)
    expected = scores.sum(0)/scores.sum()
    torch.testing.assert_close(global_panel.weights,expected.expand(3,-1))
    masses = scores.sum(1)/scores.sum()
    assert global_panel.metrics['teacher_reference_mass_min']==pytest.approx(masses.min())
    assert global_panel.metrics['teacher_reference_mass_max']==pytest.approx(masses.max())
    assert global_panel.metrics['teacher_reference_mass_ess']==pytest.approx(1/masses.square().sum())
    assert not global_panel.weights.requires_grad
    assert probabilities.grad is None
    for mode in ('reference',):
        other = context(replace(config,algorithm='icon-c',teacher_conditioning=mode),probabilities,anchors)
        torch.testing.assert_close(other.pool,global_panel.pool)
        assert not torch.allclose(other.weights.mean(0),expected)
    indices = global_panel.sample_indices(20000,torch.Generator().manual_seed(4))
    observed = indices.flatten().bincount(minlength=4).double()/indices.numel()
    torch.testing.assert_close(observed,expected,atol=.01,rtol=0)


def test_global_single_reference_and_extreme_beta():
    config = Config(algorithm='icon-g',n=4,hidden=4,layers=1,teacher_prior='mutation',teacher_candidates=4,
                    teacher_score_power=1e6,teacher_conditioning='global').validate()
    probabilities = torch.tensor([[.1,.2,.8,.9]],dtype=torch.double)
    anchors = torch.zeros((1,4),dtype=torch.long)
    result = context(config,probabilities,anchors)
    reference = context(replace(config,algorithm='icon-c',teacher_conditioning='reference'),probabilities,anchors)
    assert torch.isfinite(result.weights).all()
    torch.testing.assert_close(result.weights,reference.weights)
    assert result.metrics['teacher_reference_mass_ess']==1


def test_global_validation_metadata_and_plot_isolation():
    config = Config(algorithm='icon-g',teacher_conditioning='global',teacher_prior='mutation').validate()
    assert config.to_dict()['teacher_conditioning']=='global'
    assert 'teacher_conditioning' not in Config().to_dict()
    for changes in (dict(classifier_type='threshold'),dict(algorithm='sequential-ct-nll'),
            dict(teacher_score_transform='identity'),dict(teacher_prob_floor=.01),
            dict(teacher_mutation_scope='own-anchor'),dict(teacher_prior='uniform'),
            dict(teacher_prior_temperature=.5)):
        with pytest.raises(ValueError,match='ICON-G|conflict'):
            replace(config,**changes).validate()
    metadata = policy_metadata(make_policy(config,2),config)
    assert metadata['teacher_normalization']=='global-reference-candidate-softmax'
    saved = dict(algorithm='icon-g',problem='qubo',n=128,epistasis=5,
        budget=10000,teacher_proposal='mutation',teacher_mutation_epsilon=.075,
        teacher_conditioning='global',margin_mode='positive')
    assert panel_method(saved,'qubo')=='ICON-G'
    assert ablation_method(saved,'qubo','normalization')=='ICON-G'


def test_global_smoke_partial_batch_and_fixed_endpoint_draws(tmp_path,capsys):
    config = Config(algorithm='icon-g',teacher_conditioning='global',n=6,epistasis=1,hidden=4,layers=1,
        teacher_prior='mutation',classifier_hidden=4,classifier_steps=1,
        classifier_batch_size=8,classifier_warmup_fe=4,teacher_candidates=8,
        ppo_epochs=2,batch_size=4,budget=13,teacher_audit=False,
        device='cpu',out=str(tmp_path/'global'))
    result = train(config)
    assert result['objective_evaluations']==13 and result['generator_updates']==8
    metrics = pd.read_csv(tmp_path/'global/metrics.csv')
    sizes = metrics.fe.diff().fillna(config.batch_size)
    active = metrics.teacher_status=='active'
    assert active.any() and active.iloc[-1]
    assert (metrics.loc[active,'teacher_train_endpoints']==
            sizes[active]*config.transfer_samples*config.ppo_epochs).all()
    assert metrics.iloc[-1]['teacher_reference_count']==1
    assert metrics.iloc[-1]['teacher_reference_mass_ess']==1
    assert capsys.readouterr().out==(tmp_path/'global/metrics.txt').read_text()
