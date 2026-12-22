from pathlib import Path

import pandas as pd
import pytest

from plot import curves, select_ablation


def run(seed, margin='positive', **changes):
    config = dict(algorithm='classifier-ct-nll', problem='qubo', n=128, epistasis=5,
        budget=10000, instance='1', seed=seed, margin_mode=margin,
        teacher_proposal='mutation', teacher_mutation_epsilon=.075)
    config.update(changes)
    return dict(config=config, path=Path(f'{seed}-{margin}-{changes}'),
                metrics=pd.DataFrame({'fe':[10,10000], 'best':[500,900]}))


def test_margin_uses_shared_completed_pairs_and_excludes_other_ablations():
    runs = [run(0), run(1), run(1,'zero'), run(2,'zero'),
            run(0,'zero',teacher_conditioning='marginal'),
            run(0,'zero',classifier_min_distance=7)]
    selected = select_ablation(runs,'qubo','margin')
    assert len(selected)==2
    assert {r['config']['seed'] for r in selected}=={1}
    assert {r['config']['_plot_method'] for r in selected}=={'ICON','Margin 0'}
    with pytest.raises(ValueError,match='no completed'):
        select_ablation([run(0)],'qubo','margin')


def test_acquisition_can_plot_one_available_variant_and_marginal_needs_zero_reference():
    runs = [run(0),run(0,algorithm='acquisition-nll')]
    assert len(select_ablation(runs,'qubo','acquisition'))==2
    with pytest.raises(ValueError,match='no completed'):
        select_ablation([run(0),run(0,'zero',teacher_conditioning='marginal')],'qubo','marginal')
    selected = select_ablation([run(0,'zero'),run(0,'zero',teacher_conditioning='marginal')],'qubo','marginal')
    assert len(selected)==2


def test_icon_curve_color_is_stable_across_grouping_and_input_order(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    captured = []
    monkeypatch.setattr(Figure, 'tight_layout', lambda *args, **kwargs: None)
    monkeypatch.setattr(Figure, 'savefig', lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, 'close', lambda figure: captured.append(figure))
    main = run(0)
    main['config']['instance_id'] = 'i1'
    baseline = run(0,algorithm='CMAL3',baseline_family='nevergrad',instance_id='i1')
    explicit = {**main,'config':{**main['config'],'_plot_method':'ICON d_H=0'}}
    ablation = {**main,'config':{**main['config'],'_plot_method':'ICON'}}
    for icon in (main, explicit, ablation):
        curves([baseline,icon], 'metrics','fe','best',tmp_path,'colors',1,uncertainty=False)
        colors = {line.get_label():line.get_color() for line in captured[-1].axes[0].lines}
        assert colors['ICON']=='#1465b3'
        assert colors['CMAL3']=='#d95f02'
    for figure in captured:
        plt._pylab_helpers.Gcf.destroy_fig(figure)
