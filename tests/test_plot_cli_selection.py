import json
from pathlib import Path
import pandas as pd
import plot


def test_sized_selection_requires_50_and_uses_requested_metric(monkeypatch, tmp_path):
    runs=[]
    for alg,seeds in [('CMAL3',range(10)),('NGOpt',range(9))]:
        for instance in range(1,6):
            for seed in seeds:
                c=dict(problem='nk',n=256,epistasis=2,budget=10000,
                       baseline_family='nevergrad',algorithm=alg,instance=instance,seed=seed)
                runs.append(dict(config=c,path=Path(f'{alg}-{instance}-{seed}'),
                                 metrics=pd.DataFrame(dict(fe=[10000],mean_reward=[.7]))))
    monkeypatch.setattr(plot,'read_runs',lambda *a,**kw:[r for r in runs if kw['config_filter'](r['config'])])
    def draw(selected, table, x, y, out, prefix, *args, **kw):
        assert len(selected)==50
        assert {r['config']['n'] for r in selected}=={256}
        assert y=='mean_reward'
        for ext in ('png','pdf'): (out/f'{prefix}-{y}-vs-{x}.{ext}').touch()
        return True
    monkeypatch.setattr(plot,'curves',draw)
    plot.plot_requested([],tmp_path,problem='nk',n=256,k=2,metric='mean_reward')
    manifest=json.loads((tmp_path/'nk-n256-k2-baseline-mean_reward-manifest.json').read_text())
    assert set(manifest['methods'])=={'CMAL3'}
    assert manifest['runs_per_method']==50
    assert (tmp_path/'nk-n256-k2-baseline-mean_reward.pdf').exists()
    assert not (tmp_path/'nk-n256-k2-baseline.pdf').exists()


def test_coloring_baseline_rejects_threshold_ablation():
    c=dict(algorithm='icon',problem='graph-coloring',budget=10000,n=128,colors=8,
           classifier_type='pairwise',teacher_proposal='mutation',margin_mode='positive',
           teacher_mutation_epsilon=4.8/112)
    assert plot.coloring_baseline_method(c)=='ICON'
    assert plot.coloring_baseline_method({**c,'classifier_type':'annealed-threshold','margin_mode':'zero'}) is None
    assert plot.coloring_baseline_method({**c,'margin_mode':'zero'}) is None


def test_nas_ablation_matches_main_mutation_epsilon():
    c=dict(algorithm='icon',problem='nasbench101',n=26,epistasis=5,budget=10000,
           classifier_type='pairwise',teacher_proposal='mutation',margin_mode='positive',
           teacher_mutation_epsilon=plot.NAS_MUTATION_EPS)
    assert plot.grouped_ablation_method(c,'nasbench101','policy-components')=='ICON'
    assert plot.grouped_ablation_method({**c,'teacher_mutation_epsilon':.075},'nasbench101','policy-components') is None


def test_unique_ratio_from_logs_and_missing_columns(tmp_path, capsys):
    for name, csv in [('good', 'fe,unique_solutions\n0,0\n10,8\n20,12\n'),
                      ('missing', 'fe,best\n10,1\n')]:
        d=tmp_path/name; d.mkdir()
        (d/'config.json').write_text(json.dumps(dict(baseline_family='nevergrad',score_direction='max')))
        (d/'metrics.csv').write_text(csv)
    runs=plot.read_runs([tmp_path],metric_columns=('fe','unique_solution_ratio'))
    assert len(runs)==1
    values=runs[0]['metrics']['unique_solution_ratio']
    assert pd.isna(values.iloc[0])
    assert values.iloc[1:].tolist()==[.8,.6]
    assert 'missing_metric_runs=1' in capsys.readouterr().out


def test_nevergrad_mean_uses_nonoverlapping_complete_ten_fe_batches():
    frame=pd.DataFrame({'fe':range(1,26),'mean_reward':range(1,26)})
    result=plot.nevergrad_batch_mean(frame)
    assert result.index.tolist()==[10,20]
    assert result.tolist()==[5.5,15.5]
    missing=plot.nevergrad_batch_mean(frame[frame.fe!=5])
    assert missing.index.tolist()==[20]
    duplicate=plot.nevergrad_batch_mean(pd.concat([frame,frame[frame.fe==5]]))
    assert duplicate.index.tolist()==[20]
