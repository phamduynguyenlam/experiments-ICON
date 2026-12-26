"""RL-EDA style random generation orders and the diversity-oriented teacher panel options."""
import csv
import json

import pytest
import torch

from conditional_transfer.classifier import EXTRA_CANDIDATE_FIELDS, PairwiseClassifierTeacher
from environment.runner import train
from main import Config, parser
from utils.continuous_policy import ContinuousARPolicy
from utils.icon_utils import make_policy, policy_metadata


def config(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=8,epistasis=1,hidden=5,device='cpu',budget=40,batch_size=4,
                    ppo_epochs=2,sequential_nll_epochs=2,sequential_kl_samples=3,classifier_steps=2,
                    classifier_warmup_fe=4,classifier_batch_size=6,teacher_candidates=16,margin_mode='positive',
                    classifier_margin_schedule='warmup-range')
    settings.update(overrides)
    return Config(**settings).validate()


# --- diversity-oriented panel options -------------------------------------------------------

def teacher(**overrides):
    cfg = config(**overrides)
    classifier = PairwiseClassifierTeacher(cfg,(2,)*cfg.n,'cpu')
    solutions = torch.tensor([[int(b) for b in f'{v:08b}'] for v in range(0,256,7)])
    classifier.observe(solutions,solutions.sum(1).double())
    return classifier


def test_best_neighbours_are_unevaluated_one_flips_of_the_best():
    classifier = teacher(teacher_best_neighbors=True)
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    best = classifier.elite_solutions(1)[0]
    assert info['teacher_best_neighbor_candidates']==len(extras)>0
    assert ((extras!=best).sum(1)==1).all()
    keys = {bytes(row.tolist()) for row in extras}
    assert not keys & set(classifier.known_fitness)






def test_categorical_best_neighbours_enumerate_all_alternatives_and_exclude_archive():
    classifier = PairwiseClassifierTeacher(config(n=3,teacher_best_neighbors=True),(2,3,3),'cpu')
    classifier.observe(torch.tensor([[0,2,1],[1,2,1]]),torch.tensor([2.,1.]))
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert {tuple(row.tolist()) for row in extras}=={(0,0,1),(0,1,1),(0,2,0),(0,2,2)}
    assert info['teacher_best_neighbor_candidates']==4








@pytest.mark.parametrize('overrides',[dict(teacher_perturb_candidates=-1),
                                      dict(teacher_perturb_candidates=4,sequential_teacher='empirical'),
                                      dict(teacher_best_neighbors=True,algorithm='acquisition-nll')])
def test_invalid_panel_options_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)




