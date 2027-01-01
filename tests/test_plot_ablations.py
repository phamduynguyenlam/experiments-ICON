from pathlib import Path

import pandas as pd
import pytest

from plot import curves, select_ablation


@pytest.mark.parametrize('group,other', [
    ('conditioning', 'Batch mean'),
    ('policy-components', 'Acquisition-NLL'),
])
def test_ablation_legend_combines_panels_and_keeps_groups_separate(tmp_path, monkeypatch, group, other):
    import json
    from matplotlib.figure import Figure
    from plot import save_ablation_figure_legend, PLOT_COLORS

    saved = []
    monkeypatch.setattr(Figure, 'savefig', lambda self, path, **kwargs: saved.append(Path(path)))
    for panel, mode, methods in (
        ('qubo', group, ['ICON']), ('nk', group, ['ICON', other]),
        ('nas', 'baseline', ['CMAL3']),
    ):
        (tmp_path/f'{panel}-manifest.json').write_text(json.dumps({
            'mode':mode, 'methods':dict.fromkeys(methods, []),
        }))
    save_ablation_figure_legend(tmp_path, group)
    prefix = f'ablation-{group}-legend'
    manifest = json.loads((tmp_path/f'{prefix}.json').read_text())
    expected = ['ICON', 'ICON w/o Mutation', other] if group=='policy-components' else ['ICON', other]
    assert list(manifest['methods']) == expected
    if group=='policy-components':
        assert manifest['display_names']['ICON w/o Mutation']=='w/o Perturbation'
    assert manifest['methods']['ICON'] == PLOT_COLORS['ICON']
    assert len(manifest['panels']) == 2
    for extension in ('pdf', 'png'):
        assert tmp_path/f'{prefix}.{extension}' in saved


def run(seed, margin='positive', **changes):
    config = dict(algorithm='icon', problem='qubo', n=128, epistasis=5,
        budget=10000, instance='1', seed=seed, margin_mode=margin,
        teacher_proposal='mutation', teacher_mutation_epsilon=.075)
    config.update(changes)
    return dict(config=config, path=Path(f'{seed}-{margin}-{changes}'),
                metrics=pd.DataFrame({'fe':[10,10000], 'best':[500,900]}))


def test_margin_uses_shared_completed_pairs_and_excludes_other_ablations():
    runs = [run(0), run(1), run(1,'zero'), run(2,'zero'),
            run(0,'zero',algorithm='icon-g',teacher_conditioning='global'),
            run(0,'zero',classifier_min_distance=7)]
    selected = select_ablation(runs,'qubo','margin')
    assert len(selected)==2
    assert {r['config']['seed'] for r in selected}=={1}
    assert {r['config']['_plot_method'] for r in selected}=={'ICON','Margin 0'}
    with pytest.raises(ValueError,match='no completed'):
        select_ablation([run(0)],'qubo','margin')


def test_acquisition_can_plot_one_available_variant():
    runs = [run(0),run(0,algorithm='acquisition-nll')]
    assert len(select_ablation(runs,'qubo','acquisition'))==2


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
    explicit = {**main,'config':{**main['config'],'_plot_method':'ICON'}}
    ablation = {**main,'config':{**main['config'],'_plot_method':'ICON'}}
    for icon in (main, explicit, ablation):
        curves([baseline,icon], 'metrics','fe','best',tmp_path,'colors',1,uncertainty=False)
        colors = {line.get_label():line.get_color() for line in captured[-1].axes[0].lines}
        assert colors['ICON']=='#1465b3'
        assert colors['CMAL3']=='#d95f02'
    for figure in captured:
        plt._pylab_helpers.Gcf.destroy_fig(figure)


def test_component_plot_skips_incomplete_method_without_reducing_others():
    runs=[run(seed,instance=instance) for instance in range(1,6) for seed in range(10)]
    runs += [run(seed,instance=instance,replay_coef=0) for instance in range(1,6) for seed in range(9)]
    selected=select_ablation(runs,'qubo','policy-components')
    assert len(selected)==50
    assert {r['config']['_plot_method'] for r in selected}=={'ICON'}


def test_conditioning_labels_separate_percentiles():
    from plot import grouped_ablation_method, PLOT_COLORS, ABLATION_GROUPS
    for kind, field, values, template in (
        ('annealed-threshold','classifier_percentile_end',(.90,.95),'Annealed threshold (end={:.2f})'),
        ('batch-quantile','classifier_quantile',(.5,.8),'Batch quantile (q={:.2f})')):
        labels=[]
        for value in values:
            config=run(0,classifier_type=kind,**{field:value})['config']
            label=grouped_ablation_method(config,'qubo','conditioning')
            assert label==template.format(value)
            assert label in PLOT_COLORS and label in ABLATION_GROUPS['conditioning']
            labels.append(label)
        assert labels[0]!=labels[1]
