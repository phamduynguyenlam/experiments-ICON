from pathlib import Path

import pandas as pd

from plot import NAS_METHODS, NAS_MUTATION_EPS, select_panel, method, panel_method


def test_nas_first_ten_seeds_include_vsd_with_legacy_instance_label():
    runs=[]
    for name in NAS_METHODS:
        for seed in range(11):
            c=dict(problem='nasbench101',n=26,epistasis=5,budget=10000,
                   instance=1 if name=='VSD' else 0,seed=seed,
                   instance_id='nasbench101-cifar10-108')
            if name.startswith('ICON-'):
                c.update(algorithm=name.lower(),classifier_type='pairwise',
                         teacher_proposal='mutation',teacher_mutation_epsilon=NAS_MUTATION_EPS,
                         margin_mode='positive')
            else:
                c.update(algorithm=name,baseline_family='vsd' if name=='VSD' else 'nevergrad')
                if name=='VSD':
                    c.update(policy='ar',prior='uniform',batch_size=10,cpe_steps=50,
                             search_steps=50,gradient_samples=128,kl_weight=.1)
            runs.append(dict(config=c,path=Path(f'{name}-{seed}'),
                             metrics=pd.DataFrame({'fe':[10,10000],'best':[.9,.95]})))
    selected=select_panel(runs,'nasbench101')
    for name in NAS_METHODS:
        rows=[r for r in selected if method(r['config'])==name]
        assert len(rows)==10
        assert {r['config']['seed'] for r in rows}==set(range(10))
        assert {int(r['config']['instance']) for r in rows}=={0}
    assert all(r['config']['instance']==1 for r in runs if r['config']['algorithm']=='VSD')
    icon=next(r['config'] for r in runs if r['config']['algorithm']=='icon-c')
    assert panel_method(dict(icon,teacher_mutation_epsilon=.075),'nasbench101') is None
