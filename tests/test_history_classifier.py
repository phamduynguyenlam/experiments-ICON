from itertools import product
import pytest
import torch
from conditional_transfer.classifier import HistoryClassifierTeacher
from conditional_transfer.strategy import ConditionalICON
from main import Config


@pytest.mark.parametrize('mode',['history-max','history-mean','batch-mean','batch-quantile'])
def test_absolute_threshold_frozen_and_labels_match_comparison(mode):
    config=Config(algorithm='icon-c',n=4,hidden=4,layers=1,classifier_type=mode,
                  classifier_hidden=4,classifier_warmup_fe=4,classifier_steps=1,
                  classifier_batch_size=16,budget=40).validate()
    teacher=HistoryClassifierTeacher(config,(2,)*4,'cpu')
    X=torch.tensor(list(product((0,1),repeat=4)))
    fitness=torch.arange(16,dtype=torch.float64)
    teacher.observe(X,fitness)
    thresholds,_=teacher.thresholds(torch.tensor([-100.,1000.]))
    expected=15. if mode=='history-max' else 7.5 if mode=='history-mean' else 450. if mode=='batch-mean' else 780.
    assert thresholds.tolist()==pytest.approx([expected,expected])
    xs,ts,labels=teacher._sample_pairs(teacher.training,thresholds,torch.Generator().manual_seed(1),fitness)
    observed=torch.tensor([teacher.known_fitness[bytes(row.tolist())] for row in xs])
    torch.testing.assert_close(labels,((observed>expected) if mode in ('batch-mean','batch-quantile') else
                                       (observed>=expected)).float())
    metrics=teacher.fit(thresholds,torch.Generator().manual_seed(2),torch.Generator().manual_seed(3))
    assert metrics['transfer_classifier_ready']
    assert thresholds.tolist()==pytest.approx([expected,expected])


def test_batch_mean_uses_current_batch_and_strict_ties():
    config=Config(algorithm='icon-c',n=2,hidden=4,layers=1,
                  classifier_type='batch-mean',classifier_hidden=4,
                  classifier_warmup_fe=2,budget=20).validate()
    teacher=HistoryClassifierTeacher(config,(2,)*2,'cpu')
    teacher.observe(torch.tensor([[0,0],[0,1],[1,0]]),torch.tensor([0.,1.,2.]))
    thresholds,_=teacher.thresholds(torch.tensor([0.,2.]))
    assert thresholds.tolist()==[1.,1.]
    xs,_,labels=teacher._sample_pairs(teacher.training,thresholds,
                                       torch.Generator().manual_seed(4),None)
    observed=torch.tensor([teacher.known_fitness[bytes(row.tolist())] for row in xs])
    torch.testing.assert_close(labels,(observed>1.).float())


@pytest.mark.parametrize('algorithm',['icon-c','sequential-ct-nll'])
@pytest.mark.parametrize('mode',['history-max','history-mean','batch-mean','batch-quantile'])
def test_history_classifier_mutation_smoke(algorithm,mode):
    config=Config(algorithm=algorithm,problem='nk',n=4,epistasis=1,hidden=4,layers=1,
        classifier_type=mode,classifier_hidden=4,classifier_warmup_fe=4,
        classifier_steps=1,classifier_batch_size=8,teacher_candidates=8,
        teacher_prior='mutation',teacher_proposal='mutation',batch_size=4,
        ppo_epochs=1,sequential_nll_epochs=1,budget=12,device='cpu').validate()
    strategy=ConditionalICON(config,2,'cpu')
    for _ in range(2):
        X=strategy.sample_solutions(4)
        strategy.updateDistribution(X,X.float().sum(-1))


def test_batch_quantile_strict_ties_partial_batch_and_validation():
    cfg=Config(classifier_type='batch-quantile',classifier_quantile=.5,n=2,
               classifier_warmup_fe=2,budget=20,hidden=4,layers=1).validate()
    assert cfg.margin_mode=='zero' and cfg.to_dict()['classifier_quantile']==.5
    assert 'classifier_quantile' not in Config().to_dict()
    teacher=HistoryClassifierTeacher(cfg,(2,2),'cpu')
    teacher.observe(torch.tensor([[0,0],[0,1],[1,0]]),torch.tensor([0.,1.,2.]))
    thresholds,metrics=teacher.thresholds(torch.tensor([0.,1.,2.]))
    assert thresholds.tolist()==[1.,1.,1.] and metrics['transfer_threshold_quantile']==.5
    xs,_,labels=teacher._sample_pairs(teacher.training,thresholds,torch.Generator().manual_seed(4),None)
    fitness=torch.tensor([teacher.known_fitness[bytes(row.tolist())] for row in xs])
    torch.testing.assert_close(labels,(fitness>1).float())
    assert teacher.thresholds(torch.tensor([7.]))[0].tolist()==[7.]
    for q in (-.1,1.1,float('nan')):
        with pytest.raises(ValueError): Config(classifier_type='batch-quantile',classifier_quantile=q).validate()
