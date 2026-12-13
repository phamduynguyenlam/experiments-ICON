"""Audit the data boundary of the two mutation-teacher training loops."""
from copy import deepcopy

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher, solution_keys, validation_key
from conditional_transfer.strategy import ConditionalOLCO
from main_olco import Config


def config(**changes):
    values=dict(algorithm='classifier-ct-nll',n=8,epistasis=1,hidden=4,layers=1,
        teacher_prior='mutation',teacher_candidates=8,classifier_warmup_fe=4,
        classifier_hidden=8,classifier_steps=2,classifier_batch_size=8,
        ppo_epochs=2,sequential_nll_epochs=2,sequential_kl_samples=2,
        teacher_audit=False,margin_mode='zero',device='cpu')
    values.update(changes)
    return Config(**values).validate()


@pytest.mark.parametrize('algorithm',['classifier-ct-nll','sequential-ct-nll'])
@pytest.mark.parametrize('mode',['bernoulli','fixed-six'])
@pytest.mark.parametrize('distance',[0,6])
def test_only_previous_evaluated_history_trains_classifier(algorithm,mode,distance,monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    strategy=ConditionalOLCO(config(algorithm=algorithm,teacher_mutation_mode=mode,
                                   classifier_min_distance=distance),2,'cpu')
    classifier=strategy.classifier
    history=torch.tensor([[int(bit) for bit in f'{i:08b}'] for i in range(32)],dtype=torch.long)
    classifier.observe(history,history.sum(1).float())
    known_before=dict(classifier.known_fitness)
    train_before=list(classifier.training)
    validation_before=list(classifier.validation)
    history_fe=classifier.past_fe
    assert train_before and validation_before
    original_fit=classifier.fit
    original_observe=classifier.observe
    original_pairs=classifier._pair_metrics
    events=[]

    def pairs(split,*args):
        assert classifier.past_fe==history_fe
        assert classifier.known_fitness==known_before
        assert split is classifier.training or split is classifier.validation
        if split is classifier.training:
            assert all(not validation_key(key) for key,_ in split)
        else:
            assert all(validation_key(key) for key,_ in split)
            assert not torch.is_grad_enabled()
        return original_pairs(split,*args)

    def fit(*args):
        assert classifier.training==train_before and classifier.validation==validation_before
        events.append('fit')
        result=original_fit(*args)
        assert result['transfer_classifier_ready']
        return result

    def observe(solutions,rewards):
        assert events==['fit']
        torch.testing.assert_close(solutions,X)
        torch.testing.assert_close(rewards,fitness)
        assert classifier.past_fe==history_fe
        events.append('observe')
        original_observe(solutions,rewards)

    monkeypatch.setattr(classifier,'fit',fit)
    monkeypatch.setattr(classifier,'observe',observe)
    monkeypatch.setattr(classifier,'_pair_metrics',pairs)
    X=strategy.sample_solutions(4)
    fitness=X.sum(1).float()  # Exactly one externally supplied evaluated batch.
    metrics=strategy.updateDistribution(X,fitness)
    assert events==['fit','observe']
    assert metrics['teacher_status']=='active'
    assert classifier.past_fe==history_fe+len(X)
    assert set(classifier.known_fitness)==set(known_before)|set(solution_keys(X))
    assert set(key for key,_ in classifier.training).isdisjoint(key for key,_ in classifier.validation)


def test_pairwise_validation_fitness_cannot_change_trained_parameters():
    cfg=config()
    left=PairwiseClassifierTeacher(cfg,(2,)*8,'cpu')
    history=torch.tensor([[int(bit) for bit in f'{i:08b}'] for i in range(64)],dtype=torch.long)
    left.observe(history,history.sum(1).float())
    right=deepcopy(left)
    assert left.validation
    # Poison only validation targets; main training and its scale must stay identical.
    right.validation=[(key,value+10000.) for key,value in right.validation]
    for classifier in (left,right):
        classifier.fit(None,torch.Generator().manual_seed(11),torch.Generator().manual_seed(12))
    assert left.s0==right.s0
    for key,value in left.model.state_dict().items():
        torch.testing.assert_close(value,right.model.state_dict()[key],atol=0,rtol=0)
