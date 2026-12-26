"""The published QUBO comparison uses matched instance and seed runs."""
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

from plot import (QUBO_ALL_METHODS, PLOT_COLORS,
                  final_mean_legend_order, instance_mean, method,
                  qubo_50_method, select_qubo_50)


def _run(name, instance, seed, *, complete=True, suffix='a'):
    config = {'problem':'qubo','n':128,'epistasis':5,'budget':10000,
              'instance':str(instance),'seed':seed}
    if name.startswith('ICON-C'):
        distance = 7 if name.endswith('=7') else 0
        config.update(algorithm='icon-g' if name=='ICON-G' else 'icon-c',teacher_proposal='mutation',
                      teacher_mutation_epsilon=.075,margin_mode='positive')
        if distance:
            config.update(classifier_min_distance=distance,classifier_distance_mode='train-filter')
    else:
        config.update(algorithm=name,baseline_family='nevergrad')
    return {'config':config,'metrics':pd.DataFrame({'fe':[10,10000 if complete else 5000],
                                                   'best':[1.,2.]}),
            'path':Path(f'{name}-{instance}-{seed}-{suffix}')}


def test_qubo_panel_has_exactly_fifty_complete_matched_runs_per_method():
    runs = [_run(name,instance,seed) for name in QUBO_ALL_METHODS
            for instance in range(1,6) for seed in range(10)]
    runs.extend([_run('ICON-C',1,0,complete=False,suffix='z'),
                 _run('ICON-C',1,0,suffix='b'),
                 _run('ICON d_H=7',1,0)])
    panel = select_qubo_50(runs)
    for name in QUBO_ALL_METHODS:
        group = [run for run in panel if method(run['config'])==name]
        assert len(group)==50
        assert len({(run['config']['instance'],run['config']['seed']) for run in group})==50
        assert '(50 runs)' not in name
    assert next(run for run in panel if method(run['config'])=='ICON-C'
                and run['config']['instance']=='1' and run['config']['seed']==0)['path'].name.endswith('-b')
    assert qubo_50_method(_run('ICON d_H=7',1,0)['config']) is None
    assert PLOT_COLORS['ICON-C'].startswith('#')


def test_qubo_panel_rejects_missing_seed():
    runs = [_run(name,instance,seed) for name in QUBO_ALL_METHODS
            for instance in range(1,6) for seed in range(10)
            if not (name=='ICON-C' and instance==5 and seed==9)]
    with pytest.raises(ValueError,match='ICON-C: 1 missing'):
        select_qubo_50(runs)


def test_partial_global_sweep_uses_identical_pairs_for_every_method():
    runs = [_run(name,instance,seed) for name in QUBO_ALL_METHODS
            for instance in range(1,6) for seed in range(10)
            if not (name=='ICON-G' and instance==5 and seed==9)]
    selected = select_qubo_50(runs)
    for name in QUBO_ALL_METHODS:
        assert len([r for r in selected if method(r['config'])==name])==49
    assert all((r['config']['instance'],r['config']['seed'])!=('5',9) for r in selected)


def test_qubo_curve_weights_instances_equally():
    mean = instance_mean([np.array([1.,3.]),np.array([3.,5.]),np.array([10.,12.])],
                         ['i1','i1','i2'])
    np.testing.assert_allclose(mean,[6.,8.])


def test_qubo_legend_ranks_raw_final_mean_high_to_low():
    labels = ['CMAL3','ICON-C','NGOpt']
    scores = {'CMAL3':900.,'ICON-C':920.,'NGOpt':910.}
    assert [labels[index] for index in final_mean_legend_order(labels,scores)] == [
        'ICON-C','NGOpt','CMAL3']
