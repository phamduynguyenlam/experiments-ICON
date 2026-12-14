"""Round-based Hamming filter for the pairwise classifier."""
import csv

import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher, STALL_DISTANCE_FIELDS
from environment.runner import train
from main import Config


def test_classifier_defaults_and_fixed_override():
    config = Config().validate()
    assert (config.classifier_min_distance,config.classifier_distance_mode,
            config.classifier_distance_schedule,config.classifier_distance_stall_rounds)==(
                6,'train-filter','fixed',50)
    assert Config(algorithm='replay-ct-nll').validate().classifier_min_distance==0
    scheduled = Config(classifier_distance_schedule='stall-increment').validate()
    assert (scheduled.classifier_min_distance,scheduled.classifier_distance_mode)==(6,'train-filter')


def test_stall_increments_once_per_50_rounds_and_resume():
    config = Config(n=11,epistasis=1,classifier_warmup_fe=0,
                    classifier_distance_schedule='stall-increment').validate()
    classifier = PairwiseClassifierTeacher(config,(2,)*11,'cpu')

    def observe(round_index, best):
        keys = torch.arange(round_index*10,(round_index+1)*10)
        x = ((keys[:,None] >> torch.arange(11)) & 1).long()
        rewards = torch.zeros(10)
        rewards[0] = best
        classifier.observe(x,rewards)

    observe(0,1)
    for round_index in range(1,50):
        observe(round_index,0)
    assert classifier.min_distance==6 and classifier.stall_rounds==49
    observe(50,0)
    assert classifier.min_distance==7 and classifier.stall_rounds==0 and classifier.past_fe==510
    restored = PairwiseClassifierTeacher(config,(2,)*11,'cpu')
    restored.load_state_dict(classifier.state_dict())
    assert restored.min_distance==7 and restored.stall_rounds==0
    for round_index in range(51,101):
        observe(round_index,0)
    assert classifier.min_distance==8
    observe(101,2)
    assert classifier.min_distance==8 and classifier.stall_rounds==0
    assert classifier.rounds_since_improvement==0
    assert classifier.distance_inputs()=={'normalized_min_distance':8/11}


def test_stall_distance_logged_in_smoke(tmp_path):
    config = Config(n=8,epistasis=1,budget=12,batch_size=4,ppo_epochs=1,
                    classifier_warmup_fe=4,classifier_steps=1,classifier_batch_size=8,
                    classifier_distance_schedule='stall-increment',classifier_distance_stall_rounds=2,
                    device='cpu',out=str(tmp_path/'smoke')).validate()
    assert train(config)['fe']==12
    with (tmp_path/'smoke'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(STALL_DISTANCE_FIELDS)<=set(rows[0])
    assert all(row['transfer_classifier_min_distance']=='6' for row in rows)
