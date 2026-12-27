"""Match the vendored VSD threshold rather than a corrected approximation."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from conditional_transfer.classifier import HistoryClassifierTeacher
from main import Config


@pytest.mark.parametrize('budget', [50, 53])
def test_annealed_rounds_match_upstream(budget):
    path = Path(__file__).resolve().parents[1]/'baseline/vsd/upstream/vsd/thresholds.py'
    spec = importlib.util.spec_from_file_location('vsd_threshold_oracle', path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    config = Config(n=4, batch_size=10, budget=budget,
                    classifier_type='annealed-threshold', classifier_warmup_fe=10,
                    classifier_percentile_start=.5, classifier_percentile_end=.95,
                    classifier_min_positives=2)
    teacher = HistoryClassifierTeacher(config,(2,)*4,'cpu')
    rounds = (budget+9)//10-1
    oracle = upstream.BudgetAnnealedThreshold(.5,.95,rounds,min_positives=2)
    teacher.thresholds(torch.zeros(10))  # Warmup must not advance the schedule.
    for index in range(rounds):
        teacher.past_fe = 10*(index+1)
        teacher.evaluation_fitness = list(np.arange(10*(index+1),dtype=float))
        expected = oracle(np.array(teacher.evaluation_fitness))
        actual, info = teacher.thresholds(torch.zeros(10))
        assert actual[0].item() == pytest.approx(expected)
        assert info['transfer_threshold_quantile'] == pytest.approx(oracle.percentile)

