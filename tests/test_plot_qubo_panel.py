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
    if name in ('ICON', 'ICON-G', 'ICON d_H=7'):
        distance = 7 if name.endswith('=7') else 0
        config.update(algorithm='icon-g' if name=='ICON-G' else 'icon',teacher_proposal='mutation',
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
    runs.extend([_run('ICON',1,0,complete=False,suffix='z'),
                 _run('ICON',1,0,suffix='b'),
                 _run('ICON d_H=7',1,0)])
    panel = select_qubo_50(runs)
    for name in QUBO_ALL_METHODS:
        group = [run for run in panel if method(run['config'])==name]
        assert len(group)==50
        assert len({(run['config']['instance'],run['config']['seed']) for run in group})==50
        assert '(50 runs)' not in name
    assert next(run for run in panel if method(run['config'])=='ICON'
                and run['config']['instance']=='1' and run['config']['seed']==0)['path'].name.endswith('-b')
    assert qubo_50_method(_run('ICON d_H=7',1,0)['config']) is None
    assert PLOT_COLORS['ICON'].startswith('#')


def test_qubo_panel_rejects_missing_seed():
    runs = [_run(name,instance,seed) for name in QUBO_ALL_METHODS
            for instance in range(1,6) for seed in range(10)
            if not (name=='ICON' and instance==5 and seed==9)]
    with pytest.raises(ValueError,match='ICON: 1 missing'):
        select_qubo_50(runs)


def test_partial_global_sweep_is_excluded_from_baselines():
    runs = [_run(name,instance,seed) for name in QUBO_ALL_METHODS
            for instance in range(1,6) for seed in range(10)
           ]
    runs.append(_run('ICON-G',1,0))
    selected = select_qubo_50(runs)
    for name in QUBO_ALL_METHODS:
        assert len([r for r in selected if method(r['config'])==name])==50
    assert all(method(r['config'])!='ICON-G' for r in selected)


def test_qubo_curve_weights_instances_equally():
    mean = instance_mean([np.array([1.,3.]),np.array([3.,5.]),np.array([10.,12.])],
                         ['i1','i1','i2'])
    np.testing.assert_allclose(mean,[6.,8.])


def test_qubo_legend_ranks_raw_final_mean_high_to_low():
    labels = ['CMAL3','ICON','NGOpt']
    scores = {'CMAL3':900.,'ICON':920.,'NGOpt':910.}
    assert [labels[index] for index in final_mean_legend_order(labels,scores)] == [
        'ICON','NGOpt','CMAL3']
