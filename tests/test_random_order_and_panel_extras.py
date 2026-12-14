"""RL-EDA style random generation orders and the diversity-oriented teacher panel options."""
import csv
import json

import pytest
import torch

from conditional_transfer.classifier import EXTRA_CANDIDATE_FIELDS, PANEL_CAP_FIELDS, PairwiseClassifierTeacher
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


def test_perturbations_flip_exactly_max_1_d_bits_of_an_elite():
    classifier = teacher(teacher_perturb_candidates=20,classifier_min_distance=3)
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert len(extras)==20 and info['teacher_perturb_bits']==3
    elites = classifier.elite_solutions(classifier.ELITE_BASES)
    distances = (extras[:,None]!=elites[None]).sum(-1)
    assert (distances==3).any(1).all()


def test_adaptive_perturbations_wait_for_a_stall():
    classifier = teacher(teacher_perturb_candidates=5,classifier_distance_schedule='adaptive')
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert extras is None and info['teacher_perturb_candidates']==0
    classifier.stall_level = 1
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert len(extras)==5 and info['teacher_perturb_bits']==max(1,classifier.min_distance)


def test_categorical_best_neighbours_enumerate_all_alternatives_and_exclude_archive():
    classifier = PairwiseClassifierTeacher(config(n=3,teacher_best_neighbors=True),(2,3,3),'cpu')
    classifier.observe(torch.tensor([[0,2,1],[1,2,1]]),torch.tensor([2.,1.]))
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert {tuple(row.tolist()) for row in extras}=={(0,0,1),(0,1,1),(0,2,0),(0,2,2)}
    assert info['teacher_best_neighbor_candidates']==4


@pytest.mark.parametrize('distance',[1,6,26])
def test_nas_perturbations_change_exact_distance_and_respect_support(distance):
    sizes = (2,)*21+(3,)*5
    classifier = PairwiseClassifierTeacher(config(n=26,classifier_min_distance=distance,
        teacher_perturb_candidates=128),sizes,'cpu')
    base = torch.tensor([[0]*21+[2]*5])
    classifier.observe(base,torch.tensor([1.]))
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(9))
    assert ((extras!=base).sum(1)==min(distance,26)).all()
    assert (extras>=0).all() and (extras<torch.tensor(sizes)).all()
    assert info['teacher_perturb_bits']==min(distance,26)


def test_binary_perturbations_preserve_legacy_draws():
    classifier = teacher(teacher_perturb_candidates=20,classifier_min_distance=3)
    rng = torch.Generator().manual_seed(11)
    elites = classifier.elite_solutions(classifier.ELITE_BASES)
    expected = elites[torch.randint(len(elites),(20,),generator=rng)].clone()
    flips = torch.rand(20,8,generator=rng).argsort(-1)[:,:3]
    expected.scatter_(1,flips,1-expected.gather(1,flips))
    actual,_ = classifier.panel_extras(torch.Generator().manual_seed(11))
    assert torch.equal(actual,expected)


def test_panel_quantile_caps_the_distance():
    classifier = teacher(classifier_min_distance=6,classifier_distance_panel_quantile=.5)
    assert classifier.min_distance==6 and classifier.model.min_distance_feature
    anchors = torch.zeros(2,8,dtype=torch.long)
    pool = torch.tensor([[1]*k+[0]*(8-k) for k in (1,2,3,4)])
    classifier.observe_panel(pool,anchors)
    assert classifier.panel_distance_cap==2 and classifier.min_distance==2 and classifier.scheduled_distance==6
    assert classifier.distance_inputs()==dict(normalized_min_distance=2/8)
    restored = teacher(classifier_min_distance=6,classifier_distance_panel_quantile=.5)
    restored.load_state_dict(classifier.state_dict())
    assert restored.panel_distance_cap==2


@pytest.mark.parametrize('overrides',[dict(classifier_distance_panel_quantile=.5),
                                      dict(classifier_distance_panel_quantile=1.5,classifier_min_distance=2),
                                      dict(teacher_perturb_candidates=-1),
                                      dict(teacher_perturb_candidates=4,sequential_teacher='empirical'),
                                      dict(teacher_best_neighbors=True,algorithm='acquisition-nll')])
def test_invalid_panel_options_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_options_are_hidden_when_off():
    saved = Config(algorithm='sequential-ct-nll').validate().to_dict()
    for name in ('classifier_distance_panel_quantile','teacher_perturb_candidates','teacher_best_neighbors'):
        assert name not in saved


def test_sequential_run_with_all_panel_options(tmp_path):
    cfg = config(classifier_distance_schedule='adaptive',classifier_distance_stall_fe=4,
                 classifier_distance_panel_quantile=.9,teacher_perturb_candidates=6,teacher_best_neighbors=True,
                 out=str(tmp_path/'run'))
    assert train(cfg)['fe']==40
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(PANEL_CAP_FIELDS)|set(EXTRA_CANDIDATE_FIELDS)<=set(rows[0])
    active = [row for row in rows if row['teacher_status']=='active']
    assert active and any(int(row['teacher_best_neighbor_candidates'])>0 for row in active)
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert 'teacher_best_neighbors' in saved and 'classifier_distance_cap' in saved
