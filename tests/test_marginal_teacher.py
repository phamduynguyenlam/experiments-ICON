from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from conditional_transfer.improvement_teacher import SampledTeacherContext
from environment.runner import train
from main import Config
from plot import panel_method
from utils.icon_utils import make_policy


def test_marginal_averages_probabilities_before_exponentiation():
    config = Config(algorithm='classifier-ct-nll', n=4, hidden=4, layers=1,
                    teacher_prior='mutation', teacher_mutation_eps=.3,
                    teacher_candidates=16, margin_mode='zero').validate()
    anchors = torch.tensor([[0,0,0,0], [1,1,1,1], [0,1,0,1]])

    class Model:
        def panel_logits(self, pool, references, margin, **kwargs):
            return pool.sum(1).double()[None, :] - 2*references.sum(1).double()[:, None]

    classifier = SimpleNamespace(config=config, action_sizes=(2,)*4, margin=0., s0=1.,
        model=Model(), known_fitness={}, adaptive_margin=False,
        observe_panel=lambda *args: None, distance_inputs=lambda: {})
    policy = make_policy(config, 2)

    def prepare():
        return SampledTeacherContext.prepare(classifier, policy, anchors, None,
            torch.Generator().manual_seed(2), torch.Generator().manual_seed(3))

    reference = prepare()
    classifier.config = replace(config, teacher_conditioning='marginal').validate()
    marginal = prepare()
    torch.testing.assert_close(reference.pool, marginal.pool)
    probabilities = classifier.model.panel_logits(marginal.pool, anchors, 0.).sigmoid()
    expected = (config.teacher_score_power*probabilities.mean(0)).softmax(0)
    torch.testing.assert_close(marginal.weights, expected.expand(len(anchors), -1))
    assert not torch.allclose(expected, reference.weights.mean(0))
    assert not torch.allclose(expected, (config.teacher_score_power*
        classifier.model.panel_logits(marginal.pool, anchors, 0.).mean(0).sigmoid()).softmax(0))
    assert not marginal.weights.requires_grad
    torch.testing.assert_close(marginal.scores, probabilities)
    assert marginal.metrics['teacher_reference_count']==len(anchors)


def test_marginal_is_separate_from_main_panel_and_rejects_incompatible_options():
    config = Config(teacher_conditioning='marginal').validate()
    assert config.to_dict()['teacher_conditioning']=='marginal'
    assert 'teacher_conditioning' not in Config().to_dict()
    for panel in ('qubo', 'nk128k4', 'nk128k5', 'nasbench101'):
        shape = dict(problem='qubo', n=128, epistasis=5) if panel=='qubo' else (
            dict(problem='nasbench101', n=26, epistasis=5) if panel=='nasbench101' else
            dict(problem='nk', n=128, epistasis=int(panel[-1])))
        saved = dict(shape, algorithm='classifier-ct-nll', budget=10000, teacher_proposal='mutation',
                     teacher_mutation_epsilon=.075, margin_mode='positive', teacher_conditioning='marginal')
        assert panel_method(saved, panel) is None
    for changes in (dict(classifier_type='threshold'), dict(teacher_score_transform='identity'),
                    dict(teacher_prob_floor=.01), dict(algorithm='acquisition-ppo')):
        with pytest.raises(ValueError, match='Marginal teacher'):
            replace(config, **changes).validate()


def test_marginal_cpu_partial_batch_budget_and_updates(tmp_path, capsys):
    config = Config(teacher_conditioning='marginal', n=6, epistasis=1, hidden=4, layers=1,
        teacher_prior='mutation', classifier_hidden=4, classifier_steps=1,
        classifier_batch_size=8, classifier_warmup_fe=4, teacher_candidates=8,
        ppo_epochs=2, batch_size=4, budget=13, teacher_audit=False,
        device='cpu', out=str(tmp_path/'marginal'))
    result = train(config)
    assert result['objective_evaluations']==13
    assert result['generator_updates']==8
    metrics = pd.read_csv(tmp_path/'marginal/metrics.csv')
    assert metrics.iloc[-1]['teacher_reference_count']==1
    assert metrics.iloc[-1]['teacher_status']=='active'
    assert capsys.readouterr().out==(tmp_path/'marginal/metrics.txt').read_text()
