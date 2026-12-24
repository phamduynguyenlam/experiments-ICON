from dataclasses import replace

import pytest

import torch


from main import Config

def test_sequential_empirical_indicator_uses_configured_margin_and_strict_comparison():
    from conditional_transfer.improvement_teacher import SampledTeacherContext
    from conditional_transfer.classifier import ClassifierTeacher
    from utils.icon_utils import make_policy
    cfg = Config(algorithm='sequential-ct-nll',n=2,budget=4000,classifier_warmup_fe=2,
                 margin_mode='negative-after-fe',margin_negative_start_fe=2000).validate()
    classifier = ClassifierTeacher(cfg,(2,2),'cpu')
    classifier.observe(torch.tensor([[0,0],[1,1]]),torch.tensor([0.,100.]))
    classifier.past_fe = 2000
    policy = make_policy(cfg,2)
    candidates = torch.tensor([[0,0],[1,1]])
    policy.sample = lambda latent,generator=None: candidates
    classifier.known_fitness[b'\x00\x00'] = 0.
    classifier.known_fitness[b'\x01\x01'] = 100.
    panel = SampledTeacherContext.from_known_fitness(classifier,policy,
        torch.tensor([[0,0]]),torch.tensor([-classifier.margin],dtype=torch.double),torch.Generator())
    assert panel.anchor_indices.tolist()==[0]
    assert panel.weights[0,0]==0  # f=0 equals f(anchor)+negative tau: a tie is not an improvement
    assert panel.weights[0,1]==1

def test_pairwise_classifier_label_is_strict_improvement():
    from conditional_transfer.classifier import PairwiseClassifierTeacher
    cfg = Config(algorithm='sequential-ct-nll',n=2,classifier_warmup_fe=0,margin_mode='zero',
                 classifier_batch_size=64).validate()
    classifier = PairwiseClassifierTeacher(cfg,(2,2),'cpu')
    assert classifier.margin==0
    classifier.s0 = 1.
    split = [(b'\x00\x00',1.),(b'\x01\x01',1.),(b'\x00\x01',2.)]
    captured = {}
    def bce(logits, labels):
        captured['labels'] = labels
        return logits.sum()*0
    classifier.bce = bce
    classifier._pair_metrics(split,None,torch.Generator().manual_seed(0),None)
    generator = torch.Generator().manual_seed(0)
    rows = torch.randint(len(split),(2,64),generator=generator)
    fx = torch.tensor([split[i][1] for i in rows[0].tolist()])
    fy = torch.tensor([split[i][1] for i in rows[1].tolist()])
    assert ((fx==fy)&(captured['labels']==1)).sum()==0  # ties, including x paired with itself, are 0
    torch.testing.assert_close(captured['labels'],(fx>fy).float())
